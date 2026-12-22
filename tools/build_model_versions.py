#!/usr/bin/env python3
"""Build a complete inventory of all model versions: weights + results.

Outputs under results/v4/:
  MODEL_VERSIONS.md       human-readable version-by-version report
  MODEL_VERSIONS.csv      long table (version x split x model)
  weights_inventory.csv   checkpoint directories and counts
  weights_files.csv       every main-version .pt file (path, version, split, model, fold, bytes)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "v4"
MODELS = [
    "lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
    "clustered_branch_1dcnn", "deepinsight_2dcnn",
]
SPLIT_LABEL = {"drug_group": "drug_group", "Dplus": "D+", "E": "E"}


def md_table(df: pd.DataFrame, floatfmt: str = ".6f") -> str:
    if df is None or len(df) == 0:
        return "_（无）_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("—" if pd.isna(v) else f"{v:{floatfmt}}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Result loaders
# --------------------------------------------------------------------------- #
def load_v0() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/split_sweep/oof_losses_21.csv")
    out = []
    for _, r in df.iterrows():
        m, sp = r["model"], r["split"]
        if sp == "drug_group" and m in {"lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"}:
            wdir = "results/models"
            wpat = f"results/models/{m}_fold{{k}}.pt"
        elif sp == "drug_group":
            wdir = f"results/extra_models/{m}"
            wpat = f"results/extra_models/{m}/fold_{{k}}_best.pt"
        else:
            wdir = f"results/split_sweep/{sp}/{m}"
            wpat = f"results/split_sweep/{sp}/{m}/fold_{{k}}_best.pt"
        out.append({
            "version_id": "v0_initial",
            "version_name": "v0 初始 7 模型 × 3 划分（3 折角色，876 维）",
            "split": sp,
            "model": m,
            "protocol": "3-role (3 train / 1 internal / 1 outer)",
            "features": "base 876",
            "optimizer": "AdamW",
            "oof206": float(r["oof_logloss_206"]),
            "oof203": float(r["oof_logloss_203_excl_dominant"]),
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": wdir,
            "n_weights": 5,
            "weights_pattern": wpat,
            "results_source": "results/split_sweep/oof_losses_21.csv",
            "notes": "初始主实验 + 2 个新模型；drug_group 的 5 主模型权重在 results/models/，2 新模型在 results/extra_models/；D+/E 在 results/split_sweep/",
        })
    return pd.DataFrame(out)


def load_v1_hpo() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/hpo/summary.csv")
    out = []
    for _, r in df.iterrows():
        m = r["model"]
        for sp, c206, c203, cfg in [
            ("drug_group", "best_oof206", "best_oof203", r["best_config"]),
            ("Dplus", "Dplus_oof206", "Dplus_oof203", r["best_config"]),
            ("E", "E_oof206", "E_oof203", r["best_config"]),
        ]:
            out.append({
                "version_id": "v1_hpo",
                "version_name": "v1 HPO 调参（7 模型，drug_group 3 折角色，876 维；D+/E 验证）",
                "split": sp,
                "model": m,
                "protocol": "3-role (HPO best selected on drug_group)",
                "features": "base 876",
                "optimizer": "AdamW",
                "oof206": float(r[c206]),
                "oof203": float(r[c203]),
                "oof206_std": np.nan,
                "oof203_std": np.nan,
                "weights_dir": "（未保存 .pt；仅 OOF/test 与 config）",
                "n_weights": 0,
                "weights_pattern": "",
                "results_source": "results/hpo/summary.csv",
                "notes": f"best_config={cfg}; baseline206={float(r['baseline_oof206']):.6f}; 无权重",
            })
    return pd.DataFrame(out)


def load_v2_aux() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/aux_sweep/oof_losses_63.csv")
    agg = (
        df.groupby(["split", "model"], as_index=False)
        .agg(
            oof206=("oof_logloss_206", "mean"),
            oof206_std=("oof_logloss_206", "std"),
            oof203=("oof_logloss_203_excl_dominant", "mean"),
            oof203_std=("oof_logloss_203_excl_dominant", "std"),
            n=("seed", "nunique"),
        )
    )
    out = []
    for _, r in agg.iterrows():
        m, sp = r["model"], r["split"]
        out.append({
            "version_id": "v2_aux",
            "version_name": "v2 辅助标签多任务（7 模型 × 3 划分 × 3 种子，3 折角色，876 维，608 输出）",
            "split": sp,
            "model": m,
            "protocol": "3-role",
            "features": "base 876",
            "optimizer": "AdamW",
            "oof206": float(r["oof206"]),
            "oof203": float(r["oof203"]),
            "oof206_std": float(r["oof206_std"]),
            "oof203_std": float(r["oof203_std"]),
            "weights_dir": f"results/aux_sweep/seed{{42,43,44}}/{sp}/{m}",
            "n_weights": 15,
            "weights_pattern": f"results/aux_sweep/seed{{s}}/{sp}/{m}/fold_{{k}}_best.pt",
            "results_source": "results/aux_sweep/oof_losses_63.csv",
            "notes": f"3 seeds mean±std; 608 outputs (206 scored + 402 aux); n_params 随输出头增大",
        })
    return pd.DataFrame(out)


def load_v3_muon() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/muon_sweep/combined_21.csv")
    out = []
    for _, r in df.iterrows():
        m, sp = r["model"], r["split"]
        for proto, wkey, c206, c203, wdir, wpat in [
            ("3-role", "three", "muon_three_206", "muon_three_203",
             f"results/muon_sweep/three/{sp}/{m}",
             f"results/muon_sweep/three/{sp}/{m}/fold_{{k}}_best.pt"),
            ("4+1", "valtest", "muon_valtest_206", "muon_valtest_203",
             f"results/muon_sweep/valtest/{sp}/{m}",
             f"results/muon_sweep/valtest/{sp}/{m}/fold_{{k}}_best.pt"),
        ]:
            out.append({
                "version_id": "v3_muon",
                "version_name": "v3 Muon 优化器对照（7 模型 × 3 划分 × 2 协议，876 维）",
                "split": sp,
                "model": m,
                "protocol": f"{proto} (Muon)",
                "features": "base 876",
                "optimizer": "Muon",
                "oof206": float(r[c206]),
                "oof203": float(r[c203]),
                "oof206_std": np.nan,
                "oof203_std": np.nan,
                "weights_dir": wdir,
                "n_weights": 5,
                "weights_pattern": wpat,
                "results_source": "results/muon_sweep/combined_21.csv",
                "notes": f"AdamW 对照: three={float(r['adam_three_206']):.6f}, valtest={float(r['adam_valtest_206']):.6f}; muon_pilot 另有 275 个探索权重",
            })
    return pd.DataFrame(out)


def load_v4_valtest() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/valtest_sweep/oof_losses_valtest.csv")
    out = []
    for _, r in df.iterrows():
        m, sp = r["model"], r["split"]
        out.append({
            "version_id": "v4_valtest",
            "version_name": "v4 4+1 协议（AdamW，7 模型 × 3 划分，876 维）",
            "split": sp,
            "model": m,
            "protocol": "4+1 (AdamW)",
            "features": "base 876",
            "optimizer": "AdamW",
            "oof206": float(r["oof_logloss_206"]),
            "oof203": float(r["oof_logloss_203_excl_dominant"]),
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": f"results/valtest_sweep/{sp}/{m}",
            "n_weights": 5,
            "weights_pattern": f"results/valtest_sweep/{sp}/{m}/fold_{{k}}_best.pt",
            "results_source": "results/valtest_sweep/oof_losses_valtest.csv",
            "notes": "4+1 乐观口径；Muon 4+1 见 v3_muon",
        })
    return pd.DataFrame(out)


def load_v5_aux_fusion() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/aux_fusion/seed42/oof_losses_21.csv")
    out = []
    for _, r in df.iterrows():
        sp = r["split"]
        out.append({
            "version_id": "v5_aux_fusion",
            "version_name": "v5 补充实验：辅助融合 / 损失 / 折加权",
            "split": sp,
            "model": "mlp",
            "protocol": "3-role (aux fusion)",
            "features": "base 876",
            "optimizer": "AdamW",
            "oof206": float(r["oof_logloss_206"]),
            "oof203": float(r["oof_logloss_203_excl_dominant"]),
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": f"results/aux_fusion/seed42/{sp}/mlp",
            "n_weights": 5,
            "weights_pattern": f"results/aux_fusion/seed42/{sp}/mlp/fold_{{k}}_best.pt",
            "results_source": "results/aux_fusion/seed42/oof_losses_21.csv",
            "notes": f"direct={float(r['oof_direct_logloss']):.6f}, indirect={float(r['oof_indirect_logloss']):.6f}, legacy_aux={float(r['legacy_aux_oof_logloss']):.6f}",
        })
    return pd.DataFrame(out)


def load_v5_loss() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/loss_experiments/summary_mean.csv")
    out = []
    for _, r in df.iterrows():
        out.append({
            "version_id": "v5_loss",
            "version_name": "v5 补充实验：辅助融合 / 损失 / 折加权",
            "split": r["split"],
            "model": "proj_1dcnn",
            "protocol": "3-role (loss ablation)",
            "features": "base 876",
            "optimizer": "AdamW",
            "oof206": float(r["oof206_mean"]),
            "oof203": float(r["oof203_mean"]),
            "oof206_std": float(r["oof206_std"]),
            "oof203_std": float(r["oof203_std"]),
            "weights_dir": "（未保存 .pt；仅 OOF/metrics）",
            "n_weights": 0,
            "weights_pattern": "",
            "results_source": "results/loss_experiments/summary_mean.csv",
            "notes": f"loss={r['loss']}; n={int(r['n'])} seeds; 3 seeds mean±std",
        })
    return pd.DataFrame(out)


def load_v5_fold_weighting() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/fold_weighting/summary.csv")
    out = []
    for _, r in df.iterrows():
        out.append({
            "version_id": "v5_fold_weighting",
            "version_name": "v5 补充实验：辅助融合 / 损失 / 折加权",
            "split": r["split"],
            "model": r["model"],
            "protocol": "3-role (fold weighting analysis)",
            "features": "base 876",
            "optimizer": "AdamW",
            "oof206": float(r["oof206"]),
            "oof203": np.nan,
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": "（未保存 .pt；仅 OOF/submission）",
            "n_weights": 0,
            "weights_pattern": "",
            "results_source": "results/fold_weighting/summary.csv",
            "notes": "OOF 不能加权；只对 test 5 折预测按 n_fit/n_outer 加权；无权重",
        })
    return pd.DataFrame(out)


def load_v6_final_handoff() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/final_handoff/summary.csv")
    out = []
    for _, r in df.iterrows():
        m = r["model"]
        out.append({
            "version_id": "v6_final_handoff_v1",
            "version_name": "v6 Final handoff v1（7 模型，drug_group 3 折角色，953 维 + smoothing 0.001）",
            "split": "drug_group",
            "model": m,
            "protocol": "3-role",
            "features": f"{r['feature_config']} {int(r['n_features'])}",
            "optimizer": "AdamW",
            "oof206": float(r["oof_logloss_206"]),
            "oof203": float(r["oof_logloss_203_excl_dominant"]),
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": f"results/final_handoff/{m}",
            "n_weights": 5,
            "weights_pattern": f"results/final_handoff/{m}/fold_{{k}}_best.pt",
            "results_source": "results/final_handoff/summary.csv",
            "notes": "tag final-handoff-v1-weights；953d + 0.001 平滑 + final 配置；check 权重在 results/final_handoff_baseline_check/ 与 res_base/",
        })
    return pd.DataFrame(out)


def load_v7_final_4plus1() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/final_4plus1/selected_summary.csv")
    out = []
    for _, r in df.iterrows():
        m = r["model"]
        out.append({
            "version_id": "v7_final_handoff_v2",
            "version_name": "v7 Final handoff v2（4+1 + drug_group，953 维，AdamW/Muon 候选 + 876 基线）",
            "split": "drug_group",
            "model": m,
            "protocol": "4+1",
            "features": f"{r['feature_config']} {int(r['n_features'])}",
            "optimizer": r["optimizer"],
            "oof206": float(r["oof_logloss_206"]),
            "oof203": float(r["oof_logloss_203_excl_dominant"]),
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": f"results/final_4plus1/{{adamw,muon}}/{m}",
            "n_weights": 10,
            "weights_pattern": f"results/final_4plus1/{{adamw,muon}}/{m}/fold_{{k}}_best.pt",
            "results_source": "results/final_4plus1/selected_summary.csv",
            "notes": f"selected={r['candidate']}; 4 candidates: adamw_953_sm/muon_953_sm/adamw_876/muon_876; tag final-handoff-v2-4plus1",
        })
    return pd.DataFrame(out)


def load_v8_final_E() -> pd.DataFrame:
    bc = json.loads((ROOT / "handoff/base_models/best_config.json").read_text(encoding="utf-8"))
    out = []
    for m, v in bc["models"].items():
        out.append({
            "version_id": "v8_final_handoff_v3",
            "version_name": "v8 Final handoff v3（4+1 + E，953 维，AdamW/Muon 候选 + 876 基线）",
            "split": "E",
            "model": m,
            "protocol": "4+1",
            "features": f"{v['feature_config']} {int(v['n_features'])}",
            "optimizer": v["optimizer"],
            "oof206": float(v["oof_logloss_206"]),
            "oof203": float(v["oof_logloss_203"]),
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": f"results/final_E/{{adamw,muon}}/{m}",
            "n_weights": 10,
            "weights_pattern": f"results/final_E/{{adamw,muon}}/{m}/fold_{{k}}_best.pt",
            "results_source": "handoff/base_models/best_config.json",
            "notes": f"selected={v['selected_candidate']}; handoff 选中 35 权重在 handoff/base_models/weights/; tag final-handoff-v3-E-4plus1",
        })
    return pd.DataFrame(out)


def load_v9_v4() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results/v4/final/summary_14.csv")
    out = []
    for _, r in df.iterrows():
        m, sp = r["model"], r["split"]
        out.append({
            "version_id": "v9_v4",
            "version_name": "v9 v4（7 模型 × 2 划分，4+1，raw PCA/raw+stats/cnn 特征 + pretrain/EMA/3 种子）",
            "split": sp,
            "model": m,
            "protocol": "4+1",
            "features": f"{r['feature']} {int(r['n_features'])}",
            "optimizer": r["optimizer"],
            "oof206": float(r["oof_logloss_206"]),
            "oof203": float(r["oof_logloss_203_excl_dominant"]),
            "oof206_std": np.nan,
            "oof203_std": np.nan,
            "weights_dir": f"results/v4/final_weights/{sp}/{m}",
            "n_weights": 5,
            "weights_pattern": f"results/v4/final_weights/{sp}/{m}/fold_{{k}}_best.pt",
            "results_source": "results/v4/final/summary_14.csv",
            "notes": f"3-seed avg OOF (seeds 42/43/44), clip={r['clip']:g}, avg={r['avg_kind']}; 权重为 seed 42 的 5 折 checkpoint；seed 43/44 权重可用 configs/final_*.json 重训",
        })
    return pd.DataFrame(out)


def load_lightgbm() -> pd.DataFrame:
    j = json.loads((ROOT / "handoff/lightgbm/lightgbm_results/metrics.json").read_text(encoding="utf-8"))
    return pd.DataFrame([{
        "version_id": "lightgbm",
        "version_name": "LightGBM 队友交付（drug_group 3 折角色，888 维 base_stats）",
        "split": "drug_group",
        "model": "lightgbm",
        "protocol": "3-role",
        "features": f"{j['feature_set']} {j['n_features']}",
        "optimizer": "LightGBM (binary, lr=0.05, 500 rounds)",
        "oof206": float(j["oof_logloss"]),
        "oof203": float(j["oof_logloss_excl_dominant"]),
        "oof206_std": np.nan,
        "oof203_std": np.nan,
        "weights_dir": "（未保存模型文件；仅 OOF/test/metrics）",
        "n_weights": 0,
        "weights_pattern": "",
        "results_source": "handoff/lightgbm/lightgbm_results/metrics.json",
        "notes": "队友交付的 LightGBM 基模型；无 .pt；用于融合对照",
    }])


# --------------------------------------------------------------------------- #
# Weight inventory
# --------------------------------------------------------------------------- #
def count_pt(path: Path) -> int:
    return len(list(path.rglob("*.pt"))) if path.exists() else 0


def build_weights_inventory() -> pd.DataFrame:
    rows = [
        ("v0_initial", "results/models", "5 主模型 drug_group 权重（25 个）", "models/{model}_fold{k}.pt", "初始主实验"),
        ("v0_initial", "results/extra_models", "2 新模型 drug_group 权重（10 个）", "extra_models/{model}/fold_{k}_best.pt", "初始 2 新模型"),
        ("v0_initial", "results/split_sweep/Dplus", "D+ 划分 7 模型权重（35 个）", "split_sweep/Dplus/{model}/fold_{k}_best.pt", "3 折角色"),
        ("v0_initial", "results/split_sweep/E", "E 划分 7 模型权重（35 个）", "split_sweep/E/{model}/fold_{k}_best.pt", "3 折角色"),
        ("v1_hpo", "（无）", "0", "-", "仅保存 OOF/test 与 config，未保存 .pt"),
        ("v2_aux", "results/aux_sweep/seed42", "105（7 模型 × 3 划分 × 5 折）", "aux_sweep/seed42/{split}/{model}/fold_{k}_best.pt", "608 输出多任务；seed 42"),
        ("v2_aux", "results/aux_sweep/seed43", "105", "aux_sweep/seed43/{split}/{model}/fold_{k}_best.pt", "seed 43"),
        ("v2_aux", "results/aux_sweep/seed44", "105", "aux_sweep/seed44/{split}/{model}/fold_{k}_best.pt", "seed 44"),
        ("v3_muon", "results/muon_sweep/three", "105（7 模型 × 3 划分 × 5 折）", "muon_sweep/three/{split}/{model}/fold_{k}_best.pt", "3 折角色 Muon"),
        ("v3_muon", "results/muon_sweep/valtest", "105", "muon_sweep/valtest/{split}/{model}/fold_{k}_best.pt", "4+1 Muon"),
        ("v3_muon_pilot", "results/muon_pilot", "275", "muon_pilot/<trial>/<protocol>/<split>/<model>/fold_{k}_best.pt", "Muon 学习率/weight decay 试点，探索用"),
        ("v4_valtest", "results/valtest_sweep/drug_group", "35（7 模型 × 5 折）", "valtest_sweep/drug_group/{model}/fold_{k}_best.pt", "4+1 AdamW，876 维"),
        ("v4_valtest", "results/valtest_sweep/Dplus", "35", "valtest_sweep/Dplus/{model}/fold_{k}_best.pt", "4+1 AdamW"),
        ("v4_valtest", "results/valtest_sweep/E", "35", "valtest_sweep/E/{model}/fold_{k}_best.pt", "4+1 AdamW"),
        ("v5_aux_fusion", "results/aux_fusion/seed42", "15（3 划分 × 5 折，mlp）", "aux_fusion/seed42/{split}/mlp/fold_{k}_best.pt", "辅助融合实验"),
        ("v5_loss", "（无）", "0", "-", "loss_experiments 仅保存 OOF/metrics"),
        ("v5_fold_weighting", "（无）", "0", "-", "fold_weighting 仅保存 OOF/submission"),
        ("v6_final_handoff_v1", "results/final_handoff", "35（7 模型 × 5 折）", "final_handoff/{model}/fold_{k}_best.pt", "drug_group 3 折角色 953d"),
        ("v6_check", "results/final_handoff_baseline_check", "25", "final_handoff_baseline_check/{model}/fold_{k}_best.pt", "v1 baseline 对照检查（5 模型）"),
        ("v6_check", "results/final_handoff_res_base", "5", "final_handoff_res_base/res_mlp/fold_{k}_best.pt", "res_mlp baseline 对照检查"),
        ("v7_final_handoff_v2", "results/final_4plus1/adamw", "35", "final_4plus1/adamw/{model}/fold_{k}_best.pt", "4+1 drug_group AdamW 953d"),
        ("v7_final_handoff_v2", "results/final_4plus1/muon", "35", "final_4plus1/muon/{model}/fold_{k}_best.pt", "4+1 drug_group Muon 953d"),
        ("v8_final_handoff_v3", "results/final_E/adamw", "35", "final_E/adamw/{model}/fold_{k}_best.pt", "4+1 E AdamW 953d"),
        ("v8_final_handoff_v3", "results/final_E/muon", "35", "final_E/muon/{model}/fold_{k}_best.pt", "4+1 E Muon 953d"),
        ("v8_handoff_selected", "handoff/base_models/weights", "35（7 模型 × 5 折）", "handoff/base_models/weights/{model}/fold_{k}_best.pt", "当前 handoff 选中的 35 权重（与 final_E 选中候选重复）"),
        ("v9_v4", "results/v4/final_weights", "70（14 格 × 5 折，seed 42）", "final_weights/{split}/{model}/fold_{k}_best.pt", "v4 最终配置 seed 42 权重；14 结果本身为 3 种子平均"),
    ]
    out = []
    for vid, d, desc, naming, note in rows:
        p = ROOT / d
        n = count_pt(p) if p.exists() else 0
        out.append({"version_id": vid, "directory": d, "n_pt": n, "naming": naming, "notes": note})
    return pd.DataFrame(out)


def build_weights_files() -> pd.DataFrame:
    rows = []
    def add(path: Path, vid: str, split: str, model: str, fold: int, seed=None, note=""):
        rows.append({
            "version_id": vid, "path": str(path.relative_to(ROOT)), "split": split,
            "model": model, "fold": fold, "seed": seed, "bytes": path.stat().st_size, "note": note,
        })

    # v0
    for m in MODELS:
        if m in {"lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn"}:
            for k in range(5):
                p = ROOT / f"results/models/{m}_fold{k}.pt"
                if p.exists(): add(p, "v0_initial", "drug_group", m, k, 42)
        else:
            for k in range(5):
                p = ROOT / f"results/extra_models/{m}/fold_{k}_best.pt"
                if p.exists(): add(p, "v0_initial", "drug_group", m, k, 42)
    for sp in ["Dplus", "E"]:
        for m in MODELS:
            for k in range(5):
                p = ROOT / f"results/split_sweep/{sp}/{m}/fold_{k}_best.pt"
                if p.exists(): add(p, "v0_initial", sp, m, k, 42)
    # v2 aux
    for s in [42, 43, 44]:
        for sp in ["drug_group", "Dplus", "E"]:
            for m in MODELS:
                for k in range(5):
                    p = ROOT / f"results/aux_sweep/seed{s}/{sp}/{m}/fold_{k}_best.pt"
                    if p.exists(): add(p, "v2_aux", sp, m, k, s)
    # v3 muon
    for proto in ["three", "valtest"]:
        for sp in ["drug_group", "Dplus", "E"]:
            for m in MODELS:
                for k in range(5):
                    p = ROOT / f"results/muon_sweep/{proto}/{sp}/{m}/fold_{k}_best.pt"
                    if p.exists(): add(p, "v3_muon", sp, m, k, 42, f"protocol={proto}")
    # muon pilot: results/muon_pilot/<trial>/<protocol>/<split>/<model>/fold_*.pt
    for p in sorted((ROOT / "results/muon_pilot").rglob("*.pt")):
        rel = p.relative_to(ROOT).parts
        trial = rel[2] if len(rel) > 2 else ""
        proto = rel[3] if len(rel) > 3 else ""
        sp = rel[4] if len(rel) > 4 else "drug_group"
        m = rel[5] if len(rel) > 5 else ""
        fm = re.search(r"fold_(\d+)", p.name)
        add(p, "v3_muon_pilot", sp, m, int(fm.group(1)) if fm else -1, None,
            f"trial={trial}, protocol={proto}")
    # v4 valtest
    for sp in ["drug_group", "Dplus", "E"]:
        for m in MODELS:
            for k in range(5):
                p = ROOT / f"results/valtest_sweep/{sp}/{m}/fold_{k}_best.pt"
                if p.exists(): add(p, "v4_valtest", sp, m, k, 42)
    # v5 aux fusion
    for sp in ["drug_group", "Dplus", "E"]:
        for k in range(5):
            p = ROOT / f"results/aux_fusion/seed42/{sp}/mlp/fold_{k}_best.pt"
            if p.exists(): add(p, "v5_aux_fusion", sp, "mlp", k, 42)
    # v6
    for m in MODELS:
        for k in range(5):
            p = ROOT / f"results/final_handoff/{m}/fold_{k}_best.pt"
            if p.exists(): add(p, "v6_final_handoff_v1", "drug_group", m, k, 42)
    for p in sorted((ROOT / "results/final_handoff_baseline_check").rglob("*.pt")):
        rel = p.relative_to(ROOT).parts
        add(p, "v6_check", "drug_group", rel[-2], int(re.search(r"fold_(\d+)", p.name).group(1)), 42)
    for p in sorted((ROOT / "results/final_handoff_res_base").rglob("*.pt")):
        add(p, "v6_check", "drug_group", "res_mlp", int(re.search(r"fold_(\d+)", p.name).group(1)), 42)
    # v7
    for opt in ["adamw", "muon"]:
        for m in MODELS:
            for k in range(5):
                p = ROOT / f"results/final_4plus1/{opt}/{m}/fold_{k}_best.pt"
                if p.exists(): add(p, "v7_final_handoff_v2", "drug_group", m, k, 42, f"optimizer={opt}")
    # v8
    for opt in ["adamw", "muon"]:
        for m in MODELS:
            for k in range(5):
                p = ROOT / f"results/final_E/{opt}/{m}/fold_{k}_best.pt"
                if p.exists(): add(p, "v8_final_handoff_v3", "E", m, k, 42, f"optimizer={opt}")
    for m in MODELS:
        for k in range(5):
            p = ROOT / f"handoff/base_models/weights/{m}/fold_{k}_best.pt"
            if p.exists(): add(p, "v8_handoff_selected", "E", m, k, 42, "selected handoff copy")
    # v9
    for sp in ["E", "drug_group"]:
        for m in MODELS:
            for k in range(5):
                p = ROOT / f"results/v4/final_weights/{sp}/{m}/fold_{k}_best.pt"
                if p.exists(): add(p, "v9_v4", sp, m, k, 42)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def build_markdown(long: pd.DataFrame, inv: pd.DataFrame) -> str:
    lines: list[str] = []
    lines.append("# 模型版本、权重与结果总览（从最开始到现在）\n")
    lines.append(
        "> 生成时间：2026-12-21。覆盖 `main` / `muon-optimizer` / `final_handoff` 分支上的全部主版本与补充实验。"
        " 每版权重目录、数量、命名和对应 OOF 都列在下面；完整逐文件清单见 `weights_files.csv`。\n"
    )
    lines.append("## 0. 一句话时间线\n")
    lines.append(
        "1. **v0 初始 7 模型 × 3 划分**（3 折角色，876 维）：建立 5 主模型 + 2 新模型，`drug_group`/`D+`/`E` 三套 OOF。\n"
        "2. **v1 HPO**：7 模型小范围调参，best 配置在 `D+`/`E` 复核（无权重，仅 OOF/test）。\n"
        "3. **v2 辅助标签多任务**：608 输出、3 种子，验证 402 个 non-scored 标签的收益。\n"
        "4. **v3 Muon 优化器**：3 折角色 + 4+1 两套协议对照。\n"
        "5. **v4 4+1 协议**：把早停/打分都放到同一折，作为后续 4+1 的基线。\n"
        "6. **v5 补充实验**：损失函数、折加权、辅助融合（mlp）。\n"
        "7. **v6 Final handoff v1**：953 维 + 0.001 平滑 + HPO final 配置，`drug_group` 3 折角色。\n"
        "8. **v7 Final handoff v2**：4+1 + `drug_group`，953 维，AdamW/Muon 候选按 OOF 选。\n"
        "9. **v8 Final handoff v3**：4+1 + `E`，953 维，AdamW/Muon 候选按 OOF 选；当前 `handoff/base_models`。\n"
        "10. **v9 v4**：7 模型 × 2 划分，raw PCA / raw+stats / cnn 特征 + 预训练微调 / EMA / 3 种子；当前最好。\n"
    )
    lines.append("\n## 1. 版本总览\n")
    overview = [
        ("v0_initial", "初始 7 模型 × 3 划分", "3 折角色", "drug_group, D+, E", "base 876", "AdamW", "105", "results/models, extra_models, split_sweep"),
        ("v1_hpo", "HPO 调参", "3 折角色", "drug_group（D+/E 复核）", "base 876", "AdamW", "0", "results/hpo（仅 OOF/test/config）"),
        ("v2_aux", "辅助标签多任务", "3 折角色", "drug_group, D+, E", "base 876（608 输出）", "AdamW", "315", "results/aux_sweep"),
        ("v3_muon", "Muon 优化器对照", "3 折角色 + 4+1", "drug_group, D+, E", "base 876", "Muon", "210（+275 pilot）", "results/muon_sweep"),
        ("v4_valtest", "4+1 协议基线", "4+1", "drug_group, D+, E", "base 876", "AdamW", "105", "results/valtest_sweep"),
        ("v5_supp", "损失/折加权/辅助融合", "3 折角色", "drug_group, D+, E", "base 876", "AdamW", "15（仅 aux_fusion）", "results/loss_experiments, fold_weighting, aux_fusion"),
        ("v6_final_handoff_v1", "Final handoff v1", "3 折角色", "drug_group", "base_pca_stats 953", "AdamW", "35", "results/final_handoff"),
        ("v7_final_handoff_v2", "Final handoff v2", "4+1", "drug_group", "base_pca_stats 953（+876 候选）", "AdamW / Muon", "70", "results/final_4plus1"),
        ("v8_final_handoff_v3", "Final handoff v3（当前 handoff）", "4+1", "E", "base_pca_stats 953（+876 候选）", "AdamW / Muon", "70（+35 handoff 选中）", "results/final_E, handoff/base_models/weights"),
        ("v9_v4", "v4 新特征 + 新配方", "4+1", "drug_group, E", "raw PCA / raw+stats / cnn_*（44–953 维）", "AdamW / Muon", "70（seed 42；14 格 × 5 折）", "results/v4/final_weights"),
    ]
    ov = pd.DataFrame(overview, columns=["version_id", "名称", "协议", "划分", "特征", "优化器", "权重数", "权重位置"])
    lines.append(md_table(ov))
    lines.append(
        "\n> **权重总数**：主版本 995 个 `.pt`（v0 105 + v2 315 + v3 210 + v4 105 + v5 15 + v6 35 + v7 70 + v8 70 + v9 70），"
        "不含 `muon_pilot` 275 个探索权重、v6 的 30 个 baseline check 权重、`handoff/base_models/weights` 的 35 个重复副本，以及 quick/smoke 目录；"
        "全部登记在册的 `.pt` 共 **1335** 个（`weights_files.csv`）。\n"
        "> **当前最好**：v9（v4）E 7 模型均值 **0.017770**、drug_group 均值 **0.019922**；单模型最好 E `mlp` **0.017390**，drug_group `proj_1dcnn` **0.019437**。\n"
    )

    # evolution of 7-model mean OOF206
    evo_rows = []
    evo_specs = [
        ("v0_initial", "v0 初始 7 模型（3 折角色）", None),
        ("v1_hpo", "v1 HPO（3 折角色，best）", None),
        ("v2_aux", "v2 辅助多任务（3 折角色，3 seeds）", None),
        ("v3_muon", "v3 Muon 3 折角色", "3-role"),
        ("v3_muon", "v3 Muon 4+1", "4+1"),
        ("v4_valtest", "v4 4+1 AdamW", None),
        ("v6_final_handoff_v1", "v6 handoff v1（drug_group 3 折角色 953d）", None),
        ("v7_final_handoff_v2", "v7 handoff v2（drug_group 4+1 953d）", None),
        ("v8_final_handoff_v3", "v8 handoff v3（E 4+1 953d）", None),
        ("v9_v4", "v9 v4（新特征/配方，3 seeds）", None),
    ]
    for vid, name, proto in evo_specs:
        sub = long[long.version_id == vid]
        if proto:
            sub = sub[sub.protocol.str.startswith(proto)]
        row = {"版本": name}
        for sp, label in [("drug_group", "drug_group"), ("Dplus", "D+"), ("E", "E")]:
            s = sub[sub.split == sp]
            row[label] = float(s["oof206"].mean()) if len(s) else np.nan
        evo_rows.append(row)
    evo = pd.DataFrame(evo_rows)
    lines.append("\n### 7 模型均值演进（OOF206，越低越好）\n")
    lines.append(md_table(evo))
    lines.append(
        "\n> 注：v1 为 HPO best（按 drug_group 选）；v6/v7/v8 为每模型选优后的均值；v9 为 14 格最终 3 种子平均。"
        " 不同协议/划分不可直接横比，此表只用于看同一列内的版本演进。\n"
    )

    best_rows = []
    for vid in ["v0_initial", "v1_hpo", "v2_aux", "v3_muon", "v4_valtest",
                "v6_final_handoff_v1", "v7_final_handoff_v2", "v8_final_handoff_v3", "v9_v4"]:
        sub = long[long.version_id == vid].sort_values("oof206")
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        best_rows.append({
            "version": vid,
            "best_split": SPLIT_LABEL.get(r["split"], r["split"]),
            "best_model": r["model"],
            "best_oof206": float(r["oof206"]),
            "feature": r["features"],
            "optimizer": r["optimizer"],
        })
    lines.append("\n### 各版本最佳单模型（OOF206）\n")
    lines.append(md_table(pd.DataFrame(best_rows)))
    lines.append("\n> v3 取 3 折角色 + 4+1 所有行中的最好；v6/v7/v8 只在各自划分内比较。\n")

    # v0
    lines.append("\n## 2. 逐版权重与结果\n")
    lines.append("### v0 初始 7 模型 × 3 划分（3 折角色，876 维）\n")
    d = long[long.version_id == "v0_initial"]
    piv = d.pivot_table(index="model", columns="split", values="oof206", aggfunc="first").reindex(MODELS)
    piv = piv.rename(columns=SPLIT_LABEL).reset_index()
    lines.append(md_table(piv))
    lines.append("\n- 权重：`results/models/`（5 主模型 drug_group，25 个）+ `results/extra_models/`（2 新模型 drug_group，10 个）+ `results/split_sweep/{Dplus,E}/`（7 模型 × 2 划分，70 个）。\n- 结果：`results/split_sweep/oof_losses_21.csv`（206/203 全表）。\n")

    # v1
    lines.append("### v1 HPO 调参（7 模型，drug_group 3 折角色，876 维）\n")
    hpo = pd.read_csv(ROOT / "results/hpo/summary.csv")
    t = hpo[["model", "baseline_oof206", "best_oof206", "delta_206", "Dplus_oof206", "E_oof206", "best_config"]].copy()
    t = t.rename(columns={"baseline_oof206": "baseline206", "best_oof206": "best206", "delta_206": "Δ206", "Dplus_oof206": "D+206", "E_oof206": "E206", "best_config": "best_config"})
    lines.append(md_table(t))
    lines.append("\n- 权重：**未保存 `.pt`**；每模型 `results/hpo/<model>/best/` 有 OOF/test/config。\n- 结果：`results/hpo/summary.csv`；完整 baseline/best/D+/E 206/203 在 `results/hpo/oof_losses_best_21.csv`。\n")

    # v2
    lines.append("### v2 辅助标签多任务（7 模型 × 3 划分 × 3 种子，3 折角色，876 维，608 输出）\n")
    d = long[long.version_id == "v2_aux"]
    for sp in ["drug_group", "Dplus", "E"]:
        sub = d[d.split == sp].set_index("model").reindex(MODELS).reset_index()
        t = sub[["model", "oof206", "oof206_std", "oof203"]].copy()
        t.columns = ["model", f"{SPLIT_LABEL[sp]} 206 mean", "206 std", f"{SPLIT_LABEL[sp]} 203 mean"]
        lines.append(f"\n**{SPLIT_LABEL[sp]}**\n")
        lines.append(md_table(t))
    lines.append("\n- 权重：`results/aux_sweep/seed{42,43,44}/{split}/{model}/fold_{k}_best.pt`（315 个）。\n- 结果：`results/aux_sweep/oof_losses_63.csv`；3 seeds mean±std。\n")

    # v3
    lines.append("### v3 Muon 优化器对照（7 模型 × 3 划分 × 2 协议，876 维）\n")
    d = long[long.version_id == "v3_muon"]
    for proto in ["3-role", "4+1"]:
        sub = d[d.protocol.str.startswith(proto)]
        piv = sub.pivot_table(index="model", columns="split", values="oof206", aggfunc="first").reindex(MODELS)
        piv = piv.rename(columns=SPLIT_LABEL).reset_index()
        lines.append(f"\n**{proto}（Muon）OOF206**\n")
        lines.append(md_table(piv))
    lines.append("\n- 权重：`results/muon_sweep/three/` 105 个 + `results/muon_sweep/valtest/` 105 个；`muon_pilot/` 另有 275 个探索权重。\n- 结果：`results/muon_sweep/combined_21.csv`（含 AdamW 对照与 203）。\n")

    # v4
    lines.append("### v4 4+1 协议（AdamW，7 模型 × 3 划分，876 维）\n")
    d = long[long.version_id == "v4_valtest"]
    piv = d.pivot_table(index="model", columns="split", values="oof206", aggfunc="first").reindex(MODELS)
    piv = piv.rename(columns=SPLIT_LABEL).reset_index()
    lines.append(md_table(piv))
    lines.append("\n- 权重：`results/valtest_sweep/{drug_group,Dplus,E}/{model}/fold_{k}_best.pt`（105 个）。\n- 结果：`results/valtest_sweep/oof_losses_valtest.csv`。\n")

    # v5
    lines.append("### v5 补充实验（损失 / 折加权 / 辅助融合）\n")
    d = long[long.version_id == "v5_aux_fusion"]
    t = d[["split", "model", "oof206", "oof203", "notes"]].copy()
    t["split"] = t["split"].map(SPLIT_LABEL)
    lines.append("\n**辅助融合（mlp，seed 42，3 折角色）**\n")
    lines.append(md_table(t))
    loss = pd.read_csv(ROOT / "results/loss_experiments/summary_mean.csv")
    lp = loss.pivot_table(index="loss", columns="split", values="oof206_mean").reset_index()
    lp = lp.rename(columns=SPLIT_LABEL)
    lines.append("\n**损失函数对照（proj_1dcnn，3 seeds 均值，OOF206）**\n")
    lines.append(md_table(lp))
    lines.append("\n- 权重：仅 `results/aux_fusion/seed42/{split}/mlp/fold_{k}_best.pt`（15 个）；loss_experiments / fold_weighting 未保存 `.pt`。\n- 结果：`results/aux_fusion/seed42/oof_losses_21.csv`、`results/loss_experiments/summary_mean.csv`、`results/fold_weighting/summary.csv`。\n")

    # v6
    lines.append("### v6 Final handoff v1（7 模型，drug_group 3 折角色，953 维 + smoothing 0.001）\n")
    d = long[long.version_id == "v6_final_handoff_v1"]
    t = d[["model", "features", "oof206", "oof203"]].copy()
    lines.append(md_table(t))
    lines.append("\n- 权重：`results/final_handoff/{model}/fold_{k}_best.pt`（35 个）；tag `final-handoff-v1-weights`。\n- 结果：`results/final_handoff/summary.csv`。\n")

    # v7
    lines.append("### v7 Final handoff v2（4+1 + drug_group，953 维，AdamW/Muon 候选 + 876 基线）\n")
    d = long[long.version_id == "v7_final_handoff_v2"]
    t = d[["model", "features", "optimizer", "oof206", "oof203", "notes"]].copy()
    lines.append(md_table(t))
    lines.append("\n- 权重：`results/final_4plus1/adamw/{model}/` + `results/final_4plus1/muon/{model}/`（70 个候选）；tag `final-handoff-v2-4plus1`。\n- 结果：`results/final_4plus1/selected_summary.csv`；候选明细 `adamw/summary.csv`、`muon/summary.csv`。\n")

    # v8
    lines.append("### v8 Final handoff v3（4+1 + E，953 维，AdamW/Muon 候选 + 876 基线；当前 handoff）\n")
    d = long[long.version_id == "v8_final_handoff_v3"]
    t = d[["model", "features", "optimizer", "oof206", "oof203", "notes"]].copy()
    lines.append(md_table(t))
    lines.append("\n- 权重：`results/final_E/adamw/{model}/` + `results/final_E/muon/{model}/`（70 个候选）；`handoff/base_models/weights/{model}/` 为选中的 35 个（与 final_E 选中候选重复）。tag `final-handoff-v3-E-4plus1`。\n- 结果：`handoff/base_models/best_config.json`、`results/final_E/{adamw,muon}/summary.csv`、`handoff/base_models/metrics_*.json`。\n")

    # v9
    lines.append("### v9 v4（7 模型 × 2 划分，4+1，raw PCA / raw+stats / cnn 特征 + pretrain/EMA/3 种子）\n")
    d = long[long.version_id == "v9_v4"]
    t = d[["split", "model", "features", "optimizer", "oof206", "oof203", "notes"]].copy()
    t["split"] = t["split"].map(SPLIT_LABEL)
    lines.append(md_table(t))
    lines.append("\n- 权重：`results/v4/final_weights/{split}/{model}/fold_{k}_best.pt`（70 个，**seed 42**）；14 个结果本身是 seeds 42/43/44 的 3 种子平均。seed 43/44 权重可用 `results/v4/configs/final_*.json` 加 `save_checkpoints=true` 重训。\n- 结果：`results/v4/final/summary_14.csv`；每格 OOF/test/提交在 `results/v4/final/{split}/{model}/`。\n")

    # LightGBM
    lines.append("### LightGBM 队友交付（drug_group 3 折角色，888 维 base_stats）\n")
    d = long[long.version_id == "lightgbm"]
    lines.append(md_table(d[["model", "features", "optimizer", "oof206", "oof203", "notes"]]))
    lines.append("\n- 权重：**未保存模型文件**；`handoff/lightgbm/lightgbm_results/` 有 OOF/test/metrics。\n- 结果：`handoff/lightgbm/lightgbm_results/metrics.json`（OOF206 0.027475 / OOF203 0.020883）。\n")

    lines.append("### 其他早期 / 辅助实验（无权重）\n")
    lines.append(
        "- 早期 active learning 曲线：`results/active_learning_legacy/active_learning_curve_legacy.csv`、`results/tables/active_learning_curve.csv`（无 `.pt`）。\n"
        "- 特征/多任务/划分 ablation：`results/tables/ablation_features.csv`、`ablation_multitask.csv`、`ablation_splits.csv`（汇总表，无 `.pt`）。\n"
        "- 概率下限诊断：`results/reassessment/probability_floor_diagnostics.csv`、`summary.json`（无 `.pt`）。\n"
        "- v4 特征探针：`results/v4_probe/`（OOF/metrics，无 `.pt`）；v4 冒烟/调参中间 run 在 `results/v4_test/`、`results/v4/runs/`（多数无 `.pt`，仅最终 14 格的 seed 42 权重在 `results/v4/final_weights/`）。\n"
        "- 这些目录没有模型权重，仅作为结果/诊断留档，未计入 995 个主版本权重。\n"
    )

    # inventory
    lines.append("\n## 3. 权重目录清单\n")
    inv2 = inv[["version_id", "directory", "n_pt", "naming", "notes"]].copy()
    lines.append(md_table(inv2))
    lines.append("\n- 逐文件清单（路径/版本/划分/模型/fold/字节数）：`results/v4/weights_files.csv`。\n")

    lines.append("\n## 4. 口径与使用注意\n")
    lines.append(
        "- **协议不可混比**：3 折角色（3 训练 / 1 内部早停 / 1 外层打分）与 4+1（4 训练 / 1 折同时早停+打分）是两种口径；4+1 是乐观上界。\n"
        "- **划分不可混比**：`drug_group`（整药分组、无同药重叠）、`D+`（严格新药）、`E`（混合：小药整组、8 个大药按记录摊折，约 7.6% 记录 / 13.1% 阳性同药重叠）三套划分难度不同，E 明显更低。\n"
        "- **当前最好**是 v9（v4）：E 均值 0.017770，drug_group 均值 0.019922；但 4+1 + E 是双重乐观口径，且 14 格是在同一 OOF 上按格选最佳。\n"
        "- **v9 权重与结果的一致性**：14 个结果是 3 种子平均；`results/v4/final_weights/` 是 seed 42 的 5 折权重。要严格复现 14 个结果，需要按 `results/v4/configs/final_*.json` 重训 seeds 43/44 并平均。\n"
        "- **未保存权重的版本**：v1 HPO、v5 loss_experiments、v5 fold_weighting、LightGBM 只有 OOF/test/config/metrics；如果后续需要这些权重，需要按各自配置重训。\n"
        "- **quick/smoke 目录**：`*_quick`、`v4_test`、`v4_probe` 是冒烟/筛选/探针结果，不作为正式版本权重；`v4_probe` 有 OOF 但无 `.pt`。\n"
    )
    lines.append("\n## 5. 关键文件索引\n")
    lines.append(
        "- 版本长表：`results/v4/MODEL_VERSIONS.csv`\n"
        "- 权重目录清单：`results/v4/weights_inventory.csv`\n"
        "- 逐权重文件清单：`results/v4/weights_files.csv`\n"
        "- v4 最终结果：`results/v4/final/summary_14.csv`、`results/v4/REPORT.md`\n"
        "- 当前 handoff：`handoff/base_models/`（v8 selected）、`handoff/base_models/best_config.json`\n"
        "- 历史 tag：`final-handoff-v1`、`final-handoff-v1-weights`、`final-handoff-v2-4plus1`、`final-handoff-v3-E-4plus1`\n"
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    frames = [
        load_v0(), load_v1_hpo(), load_v2_aux(), load_v3_muon(), load_v4_valtest(),
        load_v5_aux_fusion(), load_v5_loss(), load_v5_fold_weighting(),
        load_v6_final_handoff(), load_v7_final_4plus1(), load_v8_final_E(), load_v9_v4(),
        load_lightgbm(),
    ]
    long = pd.concat(frames, ignore_index=True)
    # normalize column order
    cols = ["version_id", "version_name", "split", "model", "protocol", "features", "optimizer",
            "oof206", "oof203", "oof206_std", "oof203_std", "weights_dir", "n_weights",
            "weights_pattern", "results_source", "notes"]
    long = long[cols]
    long.to_csv(OUT_DIR / "MODEL_VERSIONS.csv", index=False)

    inv = build_weights_inventory()
    inv.to_csv(OUT_DIR / "weights_inventory.csv", index=False)

    wf = build_weights_files()
    wf.to_csv(OUT_DIR / "weights_files.csv", index=False)

    md = build_markdown(long, inv)
    (OUT_DIR / "MODEL_VERSIONS.md").write_text(md, encoding="utf-8")
    print(f"wrote {OUT_DIR/'MODEL_VERSIONS.md'} ({len(long)} result rows)")
    print(f"wrote {OUT_DIR/'MODEL_VERSIONS.csv'}")
    print(f"wrote {OUT_DIR/'weights_inventory.csv'} ({len(inv)} rows)")
    print(f"wrote {OUT_DIR/'weights_files.csv'} ({len(wf)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

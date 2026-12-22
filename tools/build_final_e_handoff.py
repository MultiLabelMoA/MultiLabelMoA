#!/usr/bin/env python3
"""Build the final handoff package under the E + 4+1 protocol.

For every model, four candidates are compared on the same E + 4+1 OOF:

  1. AdamW, 953d base_pca_stats + 0.001 smoothing + final config  (new)
  2. Muon,  953d base_pca_stats + 0.001 smoothing + final config  (new)
  3. AdamW, 876d base, no smoothing, baseline config              (existing valtest_sweep/E)
  4. Muon,  876d base, no smoothing, baseline arch + Muon lr      (existing muon_sweep/valtest/E)

The candidate with the lowest 206-column OOF is selected per model.  The selected
weights / OOF / test predictions / configs overwrite ``handoff/base_models/``.

WARNING: E is the mixed split (8 large drugs split across folds; 7.60% record /
13.08% positive same-drug overlap in fit) and 4+1 uses the scoring fold for
early stopping.  This package is therefore doubly optimistic and must not be
compared with drug_group / D+ / 3-role results.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import extra_preprocessing as ep  # noqa: E402
import train_split_sweep as base  # noqa: E402

HANDOFF = ROOT / "handoff" / "base_models"
FOLDS = ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv"
FEATURES_DIR = "results/features_E"
TRANSFORMERS_DIR = ROOT / "results" / "transformers_E"
MODELS = ["lr", "mlp", "res_mlp", "proj_1dcnn", "direct_1dcnn",
          "clustered_branch_1dcnn", "deepinsight_2dcnn"]

# id, optimizer, feature_config, n_features, smoothing, config_set, path template
CANDIDATES = [
    ("adamw_953_sm", "adamw", "base_pca_stats", 953, 0.001, "final", "results/final_E/adamw/{m}"),
    ("muon_953_sm", "muon", "base_pca_stats", 953, 0.001, "final", "results/final_E/muon/{m}"),
    ("adamw_876", "adamw", "base", 876, 0.0, "baseline", "results/valtest_sweep/E/{m}"),
    ("muon_876", "muon", "base", 876, 0.0, "baseline_muon", "results/muon_sweep/valtest/E/{m}"),
]


def sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> int:
    data = ep.load_extra_data(folds_file=FOLDS)
    y = data["y"]
    keep = base.dominant_keep_mask(data["folds"], y)

    rows = []
    selection = {}
    configs = {}
    for m in MODELS:
        cand_rows = []
        for cid, opt, fc, nf, sm, cs, tmpl in CANDIDATES:
            d = ROOT / tmpl.format(m=m)
            if not (d / "oof.npy").is_file() or not (d / "test_mean.npy").is_file():
                print(f"[skip] {m} candidate {cid}: missing {d}")
                continue
            oof = np.load(d / "oof.npy")
            test = np.load(d / "test_mean.npy")
            ll206 = float(common.columnwise_logloss(y, oof))
            ll203 = float(common.columnwise_logloss(y[:, keep], oof[:, keep]))
            metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            ck = torch.load(d / "fold_0_best.pt", map_location="cpu", weights_only=False)
            fold = pd.read_csv(d / "fold_metrics.csv").assign(model=m, candidate=cid)
            cand_rows.append(
                {
                    "model": m,
                    "candidate": cid,
                    "optimizer": opt,
                    "feature_config": fc,
                    "n_features": nf,
                    "smoothing": sm,
                    "config_set": cs,
                    "oof_logloss_206": ll206,
                    "oof_logloss_203": ll203,
                    "fold_mean": metrics.get("fold_mean"),
                    "fold_std": metrics.get("fold_std"),
                    "n_params": metrics.get("n_params"),
                    "total_seconds": metrics.get("total_seconds"),
                    "source_dir": str(d.relative_to(ROOT)),
                    "train_config": ck.get("train_config"),
                    "model_config": ck.get("model_config"),
                    "muon": ck.get("muon") or metrics.get("muon"),
                    "fold_metrics": fold,
                }
            )
        if not cand_rows:
            raise RuntimeError(f"no candidates for {m}")
        # Lowest 206 OOF; tie-break by 203 then candidate order (953+smoothing first).
        order = {c[0]: i for i, c in enumerate(CANDIDATES)}
        cand_rows.sort(key=lambda r: (r["oof_logloss_206"], r["oof_logloss_203"], order[r["candidate"]]))
        chosen = cand_rows[0]
        selection[m] = cand_rows
        rows.append(
            {
                "model": m,
                "display_name": base.MODEL_DISPLAY[m],
                "candidate": chosen["candidate"],
                "optimizer": chosen["optimizer"],
                "feature_config": chosen["feature_config"],
                "n_features": chosen["n_features"],
                "smoothing": chosen["smoothing"],
                "config_set": chosen["config_set"],
                "oof_logloss_206": chosen["oof_logloss_206"],
                "oof_logloss_203_excl_dominant": chosen["oof_logloss_203"],
                "fold_mean": chosen["fold_mean"],
                "fold_std": chosen["fold_std"],
                "n_params": chosen["n_params"],
                "total_seconds": chosen["total_seconds"],
                "source_dir": chosen["source_dir"],
            }
        )
        configs[m] = {
            "candidate": chosen["candidate"],
            "protocol": "valtest_4train_1val_test",
            "optimizer": chosen["optimizer"],
            "feature_config": chosen["feature_config"],
            "n_features": chosen["n_features"],
            "smoothing": chosen["smoothing"],
            "config_set": chosen["config_set"],
            "train_config": chosen["train_config"],
            "model_config": chosen["model_config"],
            "muon": chosen["muon"],
            "weights": f"weights/{m}/fold_{{0..4}}_best.pt",
            "transformers": "transformers/fold_{0..4}_transformers.pkl",
        }
        print(
            f"{m:24s} -> {chosen['candidate']:14s} 206={chosen['oof_logloss_206']:.6f} "
            f"203={chosen['oof_logloss_203']:.6f} | "
            + ", ".join(f"{r['candidate']}={r['oof_logloss_206']:.6f}" for r in cand_rows)
        )

    # ---- overwrite handoff package ----
    HANDOFF.mkdir(parents=True, exist_ok=True)
    oofs, tests = [], []
    fold_frames = []
    for m in MODELS:
        chosen = selection[m][0]
        d = ROOT / chosen["source_dir"]
        oofs.append(np.load(d / "oof.npy"))
        tests.append(np.load(d / "test_mean.npy"))
        np.save(HANDOFF / f"oof_{m}.npy", oofs[-1])
        np.save(HANDOFF / f"test_{m}.npy", tests[-1])
        wdst = HANDOFF / "weights" / m
        if wdst.exists():
            shutil.rmtree(wdst)
        wdst.mkdir(parents=True, exist_ok=True)
        for p in sorted(d.glob("fold_*_best.pt")):
            shutil.copy2(p, wdst / p.name)
        metrics_out = {
            "model": m,
            "protocol": "valtest_4train_1val_test",
            "candidate": chosen["candidate"],
            "optimizer": chosen["optimizer"],
            "feature_config": chosen["feature_config"],
            "n_features": chosen["n_features"],
            "smoothing": chosen["smoothing"],
            "config_set": chosen["config_set"],
            "oof_logloss": chosen["oof_logloss_206"],
            "oof_logloss_excl_dominant": chosen["oof_logloss_203"],
            "fold_mean": chosen["fold_mean"],
            "fold_std": chosen["fold_std"],
            "n_params": chosen["n_params"],
            "total_seconds": chosen["total_seconds"],
            "train_config": chosen["train_config"],
            "model_config": chosen["model_config"],
            "muon": chosen["muon"],
            "candidate_scores": {
                r["candidate"]: {
                    "oof_logloss_206": r["oof_logloss_206"],
                    "oof_logloss_203": r["oof_logloss_203"],
                }
                for r in selection[m]
            },
        }
        (HANDOFF / f"metrics_{m}.json").write_text(
            json.dumps(metrics_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        fold_frames.append(pd.read_csv(d / "fold_metrics.csv").assign(model=m, candidate=chosen["candidate"]))
    np.save(HANDOFF / "oof_stack.npy", np.stack(oofs, axis=0).astype(np.float32))
    np.save(HANDOFF / "test_stack.npy", np.stack(tests, axis=0).astype(np.float32))
    np.save(HANDOFF / "oof_sig_id.npy", np.asarray(data["train_sig_id"], dtype=str))
    np.save(HANDOFF / "test_sig_id.npy", np.asarray(data["test_sig_id"], dtype=str))
    np.save(HANDOFF / "test_is_trt.npy", data["test_is_trt"])
    pd.concat(fold_frames, ignore_index=True).to_csv(HANDOFF / "fold_metrics.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(HANDOFF / "summary.csv", index=False)
    (HANDOFF / "configs.json").write_text(json.dumps(configs, ensure_ascii=False, indent=2), encoding="utf-8")

    # transformers + feature config (E, fit-only on 4 folds)
    tdst = HANDOFF / "transformers"
    tdst.mkdir(parents=True, exist_ok=True)
    for p in sorted(TRANSFORMERS_DIR.glob("fold_*_transformers.pkl")):
        shutil.copy2(p, tdst / p.name)
    shutil.copy2(ROOT / "results" / "feature_configs.json", HANDOFF / "feature_configs.json")
    e_manifest = ROOT / "results" / "features_E" / "manifest.json"
    if e_manifest.is_file():
        shutil.copy2(e_manifest, HANDOFF / "feature_manifest.json")

    # ---- best_config.json ----
    best_config = {
        "version": "final-base-handoff-E-4plus1-v1",
        "protocol": "E + valtest_4train_1val_test (fit 4 folds / val+test 1 fold)",
        "split": "E (mixed: 3,280 small drugs whole; 8 large drugs split across folds; 7.60% record-level / 13.08% positive-level same-drug overlap in fit; 10/206 labels affected)",
        "folds": "MoA_CV_v1_seed42(1)/folds_E.csv",
        "features_dir": FEATURES_DIR,
        "feature_configs": "per model: base (876) or base_pca_stats (953)",
        "label_smoothing": "per model: 0.0 or 0.001",
        "seed": 42,
        "selection_rule": "under E + 4+1, compare 4 candidates per model (AdamW/Muon x 876 base / 953 base_pca_stats+0.001 smoothing); choose lowest 206 OOF; tie-break prefers 953+smoothing",
        "optimistic": True,
        "mixed_split": True,
        "note": "E is the mixed split (same-drug overlap) and 4+1 uses the scoring fold for early stopping; OOF is doubly optimistic and NOT comparable to drug_group / D+ / 3-role results. Selected per model on the same OOF, so selection itself is also optimistic.",
        "candidates": [
            {"id": c[0], "optimizer": c[1], "feature_config": c[2], "n_features": c[3],
             "smoothing": c[4], "config_set": c[5], "path": c[6]}
            for c in CANDIDATES
        ],
        "models": {
            m: {
                "selected_candidate": configs[m]["candidate"],
                "optimizer": configs[m]["optimizer"],
                "feature_config": configs[m]["feature_config"],
                "n_features": configs[m]["n_features"],
                "smoothing": configs[m]["smoothing"],
                "config_set": configs[m]["config_set"],
                "oof_logloss_206": selection[m][0]["oof_logloss_206"],
                "oof_logloss_203": selection[m][0]["oof_logloss_203"],
                "candidate_scores": {
                    r["candidate"]: {
                        "oof_logloss_206": r["oof_logloss_206"],
                        "oof_logloss_203": r["oof_logloss_203"],
                    }
                    for r in selection[m]
                },
                "train_config": configs[m]["train_config"],
                "model_config": configs[m]["model_config"],
                "muon": configs[m]["muon"],
                "weights": f"weights/{m}/fold_{{0..4}}_best.pt",
                "transformers": "transformers/fold_{0..4}_transformers.pkl",
            }
            for m in MODELS
        },
    }
    (HANDOFF / "best_config.json").write_text(
        json.dumps(best_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- README ----
    readme = f"""# 基模 HANDOFF 交付包（最终版：E + 4+1）

本目录是 **E 划分 + 4+1 协议** 下的基模交付包：每个模型在 4 个候选中按 206 列 OOF 选出最佳，权重、OOF、测试预测与配置已覆盖写入。

> **双重口径警告**：E 是混合划分（8 个大药物按记录摊到 5 折；记录级 fit 同药重叠 7.60%、训练池 9.67%；阳性级 fit 13.08%、训练池 17.92%；10/206 个标签受影响）；4+1 又用评分折早停。因此本包 OOF 是**双重乐观上界**，不能与 `drug_group` / D+ / 3 折主结果直接混比；本包内“每模型选最佳候选”也用了同一份 OOF，选择本身同样偏乐观。

## 1. 协议与特征

- 划分：`MoA_CV_v1_seed42(1)/folds_E.csv`（E 混合划分；每折 4,333–4,437 条）。
- 协议：**4+1**——每轮 `fit` 4 折（80%），`val+test` 1 折；早停、最佳 epoch、最终打分都用这一折；测试预测 5 折等权平均，358 条 `ctl_vehicle` 置 0。
- 特征：每模型可能是 `base`（876 维 = g 772 + c 100 + cond 4）或 `base_pca_stats`（953 维 = 上述 + PCA 50+15 + 行统计 12），见 `best_config.json` / `configs.json`。
- 训练损失：`smoothing=0.001` 的 `WeightedSmoothedBCE` 或普通 BCE（0.0）；早停/OOF/测试始终用硬标签 206 列 BCE。
- 每折标准化/PCA/行统计/聚类/DeepInsight 映射只在当折 `fit` 行拟合（E 的 4 折 fit）；`transformers/` 是 E 的 fit-only 特征变换器，`feature_manifest.json` 记录每折 fit 大小与 PCA 方差。
- seed 42；7 模型 × 5 折。

## 2. 每模型最终选择

| 模型 | 选择候选 | 优化器 | 特征 | 平滑 | 最终 206 | 最终 203 |
|---|---|---|---|---:|---:|---:|
"""
    for r in sorted(rows, key=lambda x: x["oof_logloss_206"]):
        readme += (
            f"| `{r['model']}` | `{r['candidate']}` | {r['optimizer']} | {r['feature_config']} ({r['n_features']}d) | "
            f"{r['smoothing']} | **{r['oof_logloss_206']:.6f}** | {r['oof_logloss_203_excl_dominant']:.6f} |\n"
        )
    readme += """
候选定义：

| 候选 | 优化器 | 特征 | 平滑 | 配置 |
|---|---|---|---|---|
| `adamw_953_sm` | AdamW | 953 `base_pca_stats` | 0.001 | `final` |
| `muon_953_sm` | Muon | 953 `base_pca_stats` | 0.001 | `final`（Muon lr map；wd=0） |
| `adamw_876` | AdamW | 876 `base` | 0.0 | baseline（既有 `valtest_sweep/E`） |
| `muon_876` | Muon | 876 `base` | 0.0 | baseline arch + Muon lr（既有 `muon_sweep/valtest/E`） |

各候选的 206/203 分数在 `best_config.json` 的 `candidate_scores` 与 `summary.csv` 中。

## 3. 文件清单

| 文件 | 内容 |
|---|---|
| `weights/<model>/fold_{0..4}_best.pt` | 35 个最终权重（7 模型 × 5 折）；checkpoint 内含 `state_dict`、`model_config`、`train_config`、`muon`、`smoothing` 等 |
| `transformers/fold_{0..4}_transformers.pkl` | E 每折 fit-only 的 StandardScaler / PCA / 行统计标准化器 |
| `feature_configs.json` | 6 组特征配置、953 维列定义、PCA 方差曲线 |
| `feature_manifest.json` | E 特征缓存 manifest：每折 fit/val 大小、PCA 方差、协议说明 |
| `best_config.json` | **最终方案**：每模型选中的候选、4 候选分数、超参、权重路径、E/4+1 双重乐观口径说明 |
| `configs.json` | 每模型实际使用的 `train_config` / `model_config` / `muon` / 特征 / 平滑 |
| `inference.py` | 从权重 + 特征缓存复现测试预测（见第 5 节） |
| `oof_<model>.npy` / `test_<model>.npy` | OOF (21,948×206) / 测试 (3,982×206)；行序分别为 folds / submission；测试 5 折等权、ctl 置 0 |
| `oof_stack.npy` / `test_stack.npy` | (7, 21,948, 206) / (7, 3,982, 206) |
| `oof_sig_id.npy` / `test_sig_id.npy` / `test_is_trt.npy` | 行序与掩码 |
| `summary.csv` | 7 模型最终选择与 206/203、fold 均值/方差、参数量、耗时、来源 |
| `fold_metrics.csv` | 35 行逐折明细（含候选与模型） |
| `metrics_<model>.json` | 单模型完整指标 + 4 候选分数 |
| `manifest.json` | 文件大小与 sha256（含 35 权重 + 5 transformers） |
| `README.md` | 本文件 |

**入库说明**：35 个权重（约 172.5 MiB）与 5 个 transformers（约 11.9 MiB）**已提交**；`oof_*.npy` / `test_*.npy` / `*_stack.npy` 等约 300 MB 预测数组在本地保留并 gitignore，可由 `inference.py` / 重训重建。`predictions/` 为本地推理输出，不进入 manifest。

## 4. 数据与评估契约

1. OOF 行序严格等于 `MoA_CV_v1_seed42(1)/folds_E.csv`；测试行序严格等于 `lish-moa/sample_submission.csv`。
2. OOF 只能用于评估/集成权重；不能再用它早停、调参或做特征选择。
3. 测试预测是 5 折等权平均；无测试标签，不能声称比 3 折版 / drug_group 版更准。
4. **E 是混合/有泄露划分，4+1 是同折早停**：本包 OOF 是双重乐观上界，不可与 `drug_group`、D+、3 折主结果、3 折 Muon、主动学习、63 多任务 OOF 直接混比。
5. 本包是单 seed（42）；每模型选最佳候选也在同一 OOF 上完成，选择偏乐观。

## 5. 推理

```bash
# 需要 results/features_E/round_{k}_test.npz（由 python src/build_features_e.py 生成）
python handoff/base_models/inference.py \
    --submission handoff/base_models/predictions/submission_res_mlp.csv
```

`inference.py` 会读取 `manifest.json` 的 `features_dir`（E 为 `results/features_E`），按每模型 `feature_config` / `model_config` / `optimizer` 重建模型并加载权重；已验证 7 个模型与 `test_<model>.npy` 最大绝对差为 0。

## 6. 复现

```bash
# 1) 构建 E 的 4+1 fit-only 953 维特征缓存
python src/build_features_e.py

# 2) 训练 E + 4+1 最终配置（AdamW / Muon）
python src/train_final_handoff.py --protocol valtest --optimizer adamw --models all \
    --config-set final --smoothing 0.001 --skip-handoff \
    --folds-file "MoA_CV_v1_seed42(1)/folds_E.csv" --features-dir results/features_E \
    --eval-split E --out-dir results/final_E/adamw
python src/train_final_handoff.py --protocol valtest --optimizer muon --models all \
    --config-set final --smoothing 0.001 --skip-handoff \
    --muon-lr-map "lr:0.05,mlp:0.02,res_mlp:0.001,proj_1dcnn:0.05,direct_1dcnn:0.005,clustered_branch_1dcnn:0.01,deepinsight_2dcnn:0.02" \
    --adam-lr 0.001 --weight-decay 0 \
    --folds-file "MoA_CV_v1_seed42(1)/folds_E.csv" --features-dir results/features_E \
    --eval-split E --out-dir results/final_E/muon

# 3) 选最佳候选并重建 handoff 包
python tools/build_final_e_handoff.py
```
"""
    (HANDOFF / "README.md").write_text(readme, encoding="utf-8")

    # ---- manifest ----
    files = {}
    for p in sorted(HANDOFF.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(HANDOFF).as_posix()
        if rel.startswith("predictions/"):
            continue
        files[rel] = {"bytes": p.stat().st_size, "sha256_16": sha256_16(p)}
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "final-base-handoff-E-4plus1-v1",
        "protocol": "E + valtest_4train_1val_test (fit 4 folds / val+test 1 fold)",
        "split": "E (mixed: 7.60% record-level / 13.08% positive-level same-drug overlap in fit)",
        "folds": "MoA_CV_v1_seed42(1)/folds_E.csv",
        "features_dir": FEATURES_DIR,
        "feature_config": "per model: base (876) or base_pca_stats (953)",
        "label_smoothing": "per model: 0.0 or 0.001",
        "optimizer": "per model: adamw or muon",
        "seed": 42,
        "n_trt": int(len(data["train_sig_id"])),
        "n_test": int(len(data["test_sig_id"])),
        "n_test_trt": int(data["test_is_trt"].sum()),
        "n_labels": common.N_SCORED,
        "models": MODELS,
        "stack_order": MODELS,
        "oof_stack_shape": [len(MODELS), int(len(data["train_sig_id"])), common.N_SCORED],
        "test_stack_shape": [len(MODELS), int(len(data["test_sig_id"])), common.N_SCORED],
        "n_weights": len(MODELS) * 5,
        "n_transformers": 5,
        "selected_candidates": {m: configs[m]["candidate"] for m in MODELS},
        "files": files,
        "note": "E 是混合/有泄露划分，4+1 用评分折早停，OOF 为双重乐观上界；不可与 drug_group/D+/3 折主结果混比。test_*.npy 的 ctl 行已置 0；OOF 行序 = folds_E.csv；test 行序 = sample_submission.csv。",
    }
    (HANDOFF / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[handoff] built E + 4+1 package in {HANDOFF} ({len(files)} files)")
    print("\nSelected per model:")
    print(df[["model", "candidate", "optimizer", "feature_config", "n_features", "smoothing",
              "oof_logloss_206", "oof_logloss_203_excl_dominant"]].sort_values("oof_logloss_206").to_string(index=False))
    print(f"\nmean 206 = {df['oof_logloss_206'].mean():.6f}; mean 203 = {df['oof_logloss_203_excl_dominant'].mean():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

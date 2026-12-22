# LightGBM 队友交付（drug_group 3 折角色，888 维 base_stats）

> 分支：`lightgbm-handoff` · 基于 `eae94d9`（final_handoff @ eae94d9） · 生成：2026-12-21

## 这个分支做什么

队友的 LightGBM 交付包：888 维 base_stats，5 折 drug_group；包含训练脚本、数据契约、回传 OOF/metrics 与集成说明。

## 代码路径

- `handoff/lightgbm/train_lightgbm.py`：训练脚本
- `src/pack_lightgbm_handoff.py`：打包脚本
- `src/build_features.py`：特征生成（如需重建）

## 配置路径

- `handoff/lightgbm/manifest.json`：数据/特征/分折契约
- `handoff/lightgbm/README.md`：交付说明
- `handoff/lightgbm/lightgbm_results/metrics.json`：训练参数与指标

## 权重路径

- **未保存 LightGBM 模型文件**（0 个权重）；`handoff/lightgbm/lightgbm_results/` 有 metrics / fold_metrics / label_metrics（OOF/test `.npy` 未入库）。
- 训练数据/特征 npz 未入库（原始数据需 Kaggle 下载，按 `handoff/lightgbm/README.md` 重建）。

## 结果

| split | model | protocol | features | optimizer | OOF206 | OOF203 |
|---|---|---|---|---|---|---|
| drug_group | lightgbm | 3-role | base_stats 888 | LightGBM (binary, lr=0.05, 500 rounds) | 0.027475 | 0.020883 |
- 最佳单模型：`lightgbm`（drug_group，0.027475）

结果文件：

- `handoff/lightgbm/lightgbm_results/metrics.json`（OOF206 0.027475 / OOF203 0.020883）
- `handoff/lightgbm/lightgbm_results/fold_metrics.csv`、`label_metrics.csv`

## 复现

```powershell
python handoff/lightgbm/train_lightgbm.py
```

## 口径与注意

- LightGBM 是独立基模型/融合对照，不属于 7 个 PyTorch 基模的 v0–v9 版本序列。
- 没有模型权重文件；只有结果与训练脚本。

## 目录说明

- `src/`、`tools/`：该版本的代码快照；`data/processed/`、`MoA_CV_v1_seed42(1)/`：分折与标签（原始 `lish-moa/` 需从 Kaggle 下载）。
- `results/`：该版本的配置、权重、metrics/summary；为控制分支体积，`oof.npy` / `test_mean.npy` / 特征缓存未入库，可按代码与配置重建。
- `PROJECT_README.md`：原仓库 README（保留项目总览与历史说明）。

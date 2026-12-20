# LightGBM E-V2.3

五轮 E 混合分折，每轮覆盖 206 个评分标签。E 对部分大药物组按记录拆分，Fit 和内验按药物隔离。每轮在 Fit 拟合细胞标准化与 PCA 后构造 898 维输入，包含 772 个基因表达、7 个基因统计、100 个细胞活性、14 个细胞 PCA 和 5 个实验条件列。

双类 Fit 任务训练 V2.2a 保守树，以内验 Binary Log Loss 为早停指标。单类 Fit 输出 `(Fit_Pos + 0.5) / (Fit_N + 1)`。V2.3 仅截断 G1 且内验无阳性的正常模型。每轮上限是该轮内验双类 G1 任务最佳迭代次数的线性 P75 向上取整，至少为 1。五轮规则冻结后再评分。训练配置见 [config/v22a.json](config/v22a.json)，模型种子固定为 2026。

## 复现

输入为官方 CSV 目录。训练和评价需要 `train_features.csv`、`train_drug.csv` 和 `train_targets_scored.csv`，测试推断需要 `test_features.csv` 和 `sample_submission.csv`。本地运行数据、模型与预测写到所选运行目录。`runs/` 已加入 Git 忽略规则。

已验收环境为 Python 3.14.6、NumPy 2.4.6、pandas 3.0.3、scikit-learn 1.9.0、SciPy 1.18.0、joblib 1.5.3、PyArrow 23.0.1。树模型在独立的 Python 3.12.16 / LightGBM 4.7.0 环境运行。若解释器已包含两部分依赖，可省略 `--lightgbm-python`。需要使用各自环境的 Python 路径时，替换下列命令中的 `python` 和 `PATH_TO_LIGHTGBM_PYTHON`。

在本目录运行以下命令。`split` 单独生成分折供核对，请使用单独目录。`all` 封装 `train` 和 `evaluate`。需续做评价时可单独运行 `evaluate`。

```sh
python train_lightgbm.py split --seed 42 --data-dir PATH_TO_OFFICIAL_CSVS --out-dir runs/split42
python train_lightgbm.py all --seed 42 --data-dir PATH_TO_OFFICIAL_CSVS --out-dir runs/seed42 --lightgbm-python PATH_TO_LIGHTGBM_PYTHON
python train_lightgbm.py all --seed 43 --data-dir PATH_TO_OFFICIAL_CSVS --out-dir runs/seed43 --lightgbm-python PATH_TO_LIGHTGBM_PYTHON
python train_lightgbm.py predict --seed 42 --data-dir PATH_TO_OFFICIAL_CSVS --out-dir runs/seed42 --lightgbm-python PATH_TO_LIGHTGBM_PYTHON
```

- `folds_E.csv` 保存 `sig_id` 及五轮角色。`training_config.json`、`frozen_iteration_config.json` 和 `.sha256` 记录配置，`iteration_cap_by_round.csv` 保存每轮上限及参考分布。
- `predictions/{v22a,v23,prior}_oof.parquet` 各有 `sig_id` 加 206 个评分标签。`oof_contract.json` 记录 V2.3 的实验协议、种子、分折和 OOF 文件摘要。`oof_summary.csv`、`round_metrics.csv` 和 `label_round_metrics.csv` 保存相应指标。
- `test_predictions/round_{0..4}.parquet` 保存逐轮测试概率，五轮等权平均写入 `test_predictions/submission_lightgbm_E_v23.csv`。测试特征使用各轮 Fit 转换器，对照组概率置零，行列顺序取自官方模板。
- 小组的严格药物分组 OOF 使用另一套协议。`src/train_extra_conv.py` 和 `tools/reassess_results.py` 的 `--lightgbm-e-run` 可验证 E-V2.3 的协议、文件摘要、每轮角色、样本行列和概率，再单独输出结果。现有严格分组 OOF 集成仅使用同协议的神经网络预测。

## 历史实验

| E 分折 | V2.2a 本地 OOF Log Loss | V2.3 本地 OOF Log Loss | Round 0–4 上限 |
|---|---:|---:|---|
| seed42 | 0.0192029300 | 0.0190104719 | 16、23、18、6、9 |
| seed43 | 0.0194604018 | 0.0192830717 | 11、16、15、9、15 |

[历史实验表](evidence/)保留 V2.1 概率收缩、V2.2 保守树和 V2.3 迭代控制的来源与指标。V2.3 运行只实施迭代控制。两种种子均来自同一原始训练集，表中成绩为本地划分稳健性结果，Kaggle 线上评分未获得。

本次迁移通过了双种子分折和迭代上限复算。使用已保存的历史模型和特征转换器，两种种子的 V2.2a/V2.3 完整 OOF 及 seed42 测试集概率均逐值复现。单标签训练和单类 Fit 回退另行做了冒烟测试。

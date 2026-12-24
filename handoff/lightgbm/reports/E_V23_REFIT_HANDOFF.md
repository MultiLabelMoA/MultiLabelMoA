# LightGBM E-V2.3-Refit 交接

两个 ZIP 内的 `inference_config.json` 固定种子、轮次、206 个标签及 898 个特征的顺序、每轮预处理参数、先验、有效树数和 Booster 的成员路径、字节数与 SHA-256。模型文本按历史产物原样打包。Refit 预处理器的源摘要与各轮冻结计划核对一致。打包时根据正式分折和原评分标签复算了合并训练池的回退状态及先验。

| 种子 | ZIP 大小（字节） | Booster | 回退 | 有效树 | SHA-256 |
|---|---:|---:|---:|---:|---|
| 42 | 30,482,772 | 1,011 | 19 | 41,461 | `953ccfde36c705eb4177c2d875de809289927b617c7211a7ffd62d373656215e` |
| 43 | 28,879,938 | 1,011 | 19 | 36,256 | `f313085e62d13ede96fa474dd2838f3fb50fdc018b2780b30bd24ad13071de53` |

两个种子各以对应轮次重新预测全部 21,948 条外验记录，每条 206 个概率，与原 Refit 外验矩阵逐元素一致，最大绝对差为 0。官方输入中抽取 8 条样本测试三个集成模式，输出列序、样本顺序和对照组置零均通过。十轮输出与两个五轮输出的等权平均在 `1e-15` 容差内一致。测试未用于估计十轮集成成绩。

## 历史模型来源与训练参考

训练流程以正式 E 分折的 `fit` 与 `internal_val` 并集为每轮训练池，在此拟合新特征转换器。双类任务按照冻结树数以固定参数训练，单类任务以合并池的 Jeffreys 平滑先验回退。外验仅预测，保持历史概率裁剪口径。完整冻结计划和原始摘要保存在 [refit_config.json](../config/refit_config.json)。

仓库附带逐轮训练入口供后续复现。提供官方 `train_features.csv`、`train_targets_scored.csv`、`train_drug.csv` 所在目录及与冻结计划 SHA-256 匹配的正式分折文件。使用新的输出目录，按种子将 `--round` 设为 0–4。入口需要能同时运行 LightGBM 4.7.0、scikit-learn、joblib、NumPy、pandas 和 SciPy 的 Python 环境。历史生产流程独立运行特征和树模型环境，版本记录在冻结配置。交付测试只使用现有权重，未执行训练入口。

```sh
python handoff/lightgbm/train_lightgbm_e_v23_refit.py --seed 42 --round 0 --data-dir PATH_TO_OFFICIAL_CSVS --folds PATH_TO_FOLDS_E_CSV --out-dir handoff/lightgbm/runs/refit/seed42/round_0
```

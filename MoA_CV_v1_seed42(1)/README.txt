MoA 训练分折正式版 v1 ｜ 2026-12-16

每套分折均含 21,948 条 trt_cp 记录，包括全零处理记录及同药重复实验。对照组和比赛测试集不在包内。
外层统一采用预设研究清单的第一个种子 42。内验采用覆盖保护，目标为每轮训练池记录数的 20%，按药物整组留出，实际数量可有偏差。模型训练种子另行记录。

文件与用途
folds_B.csv       B 记录级多标签分层，允许外验同药
folds_D.csv       D 严格药物分组与多标签分层
folds_Dplus.csv   D+ 严格分组且兼顾记录数量
folds_E.csv       E 混合分层，记录数不超过 19 的药物整组分配，其余按记录分层
labels.csv        206 个评分标签，label_index 从 0 开始，按 label 列顺序取目标和输出概率
audit.csv         各折实际内验种子、三类记录及药物数、同药重叠与零阳性标签数
version.csv       正式版本、研究来源、分折参数和源文件摘要
SHA256.txt        本包内容校验值

每轮只读一种方案的一个 round 列。outer_fold 表示外验折号，范围为 0 至 4，对应研究表第 1 至 5 折。
第 1 轮读 round_0，第 5 轮读 round_4。fit 表示实际拟合，internal_val 表示内部验证，outer_val 表示外层验证。
每条记录恰好做一次外验，内验独立留出，次数可以为 0 至 4。不能通过外验折号加一推断内验集。
所有方案的拟合与内验均无同药交集。D 和 D+ 三组互斥。B 和 E 单独解释外验同药重叠。
按 sig_id 一对一连接训练特征和评分标签，读取 drug_id 时按字符串处理。不得把编号、折号或用途作为模型特征。
只在 fit 上拟合预处理和模型。internal_val 供调参和早停，outer_val 供最终评价和折外预测。
各轮须保留全部 206 列，按组内约定处理单类别目标。先核对普通 MLP 第 1 轮，再扩展到完整五折。
汇总时按 sig_id 和标签顺序核对每条记录仅有一份折外概率。包内不含原始特征、逐样本标签值或模型。

在解压目录内使用 pandas 读取的示例
import pandas as pd
folds = pd.read_csv("folds_D.csv", dtype={"sig_id": str, "drug_id": str}).set_index("sig_id", verify_integrity=True)
targets = pd.read_csv("labels.csv")["label"].tolist()
for k in range(5):
    role = folds[f"round_{k}"]
    fit_ids = folds.index[role == "fit"]
    inner_ids = folds.index[role == "internal_val"]
    outer_ids = folds.index[role == "outer_val"]
    assert set(outer_ids) == set(folds.index[folds.outer_fold == k])
    print(k, len(fit_ids), len(inner_ids), len(outer_ids))

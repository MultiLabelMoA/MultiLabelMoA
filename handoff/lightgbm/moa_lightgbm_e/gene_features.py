"""从一条记录的 772 个读数提取 7 个统计量。"""
import numpy as np
import pandas as pd
from scipy import stats

GENE_COLUMNS = tuple(f"g-{i}" for i in range(772))
GENE_STAT_COLUMNS = ("Gene_Mean", "Gene_Median", "Gene_Std", "Gene_IQR",
                     "Gene_Skew", "Gene_Kurtosis", "Gene_MeanAbs")


def build_gene_statistics(x_gene: pd.DataFrame) -> pd.DataFrame:
    """输入按原始列顺序排列的 DataFrame，输出保留同一个样本索引。"""
    if tuple(x_gene.columns) != GENE_COLUMNS:
        raise ValueError("基因表达列名或顺序不符合 g-0 至 g-771")
    a = x_gene.to_numpy(dtype=np.float64)
    bad = ~np.isfinite(a)
    if bad.any():
        row, col = np.argwhere(bad)[0]
        raise ValueError(f"基因读数非有限值，sig_id={x_gene.index[row]}，列={GENE_COLUMNS[col]}")
    # 每一行只与自身的 772 个读数有关。线性插值用于四分位数和中位数。
    q25, median, q75 = np.quantile(a, [.25, .5, .75], axis=1, method="linear")
    sd = a.std(axis=1, ddof=1)
    constant = sd == 0
    if constant.any():
        raise ValueError(f"样本内基因读数恒定，偏度和峰度无定义，sig_id={x_gene.index[constant][0]}")
    values = (a.mean(axis=1), median, sd, q75-q25,
              stats.skew(a, axis=1, bias=False),
              stats.kurtosis(a, axis=1, fisher=True, bias=False), np.abs(a).mean(axis=1))
    result = pd.DataFrame(dict(zip(GENE_STAT_COLUMNS, values)), index=x_gene.index)
    if not np.isfinite(result.to_numpy()).all():
        row, col = np.argwhere(~np.isfinite(result.to_numpy()))[0]
        raise ValueError(f"基因统计量非有限值，sig_id={result.index[row]}，列={result.columns[col]}")
    return result

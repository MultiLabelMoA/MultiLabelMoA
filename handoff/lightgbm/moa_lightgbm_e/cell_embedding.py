"""当前轮的细胞标准化与 14 维 PCA。"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

CELL_COLUMNS = tuple(f"c-{i}" for i in range(100))
CELL_PC_COLUMNS = tuple(f"Cell_PC{i:02}" for i in range(1, 15))


def check_cells(x_cell):
    if tuple(x_cell.columns) != CELL_COLUMNS:
        raise ValueError("细胞活性列名或顺序不符合 c-0 至 c-99")
    bad = ~np.isfinite(x_cell.to_numpy(dtype=np.float64))
    if bad.any():
        row, col = np.argwhere(bad)[0]
        raise ValueError(f"细胞读数非有限值，sig_id={x_cell.index[row]}，列={CELL_COLUMNS[col]}")


def fit_cell_embedding(x_fit_cell: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame]:
    """仅接收本轮 fit 的细胞活性，估计列尺度和主成分方向。"""
    check_cells(x_fit_cell)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=len(CELL_PC_COLUMNS), svd_solver="full",
                    whiten=False, random_state=2026)),
    ])
    pipeline.fit(x_fit_cell)
    return pipeline, transform_cell_embedding(x_fit_cell, pipeline)


def transform_cell_embedding(x_cell: pd.DataFrame, fitted_pipeline: Pipeline) -> pd.DataFrame:
    """用已经冻结的均值、尺度与主成分方向计算坐标。"""
    check_cells(x_cell)
    check_is_fitted(fitted_pipeline)
    values = fitted_pipeline.transform(x_cell)
    return pd.DataFrame(values, index=x_cell.index, columns=CELL_PC_COLUMNS)

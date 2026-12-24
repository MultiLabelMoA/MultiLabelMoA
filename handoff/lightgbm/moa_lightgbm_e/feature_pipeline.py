"""拼接统一特征列，保留 sig_id 作为索引。"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .splits import require
from .cell_embedding import CELL_COLUMNS, CELL_PC_COLUMNS, fit_cell_embedding, transform_cell_embedding
from .condition_features import CONDITION_COLUMNS, build_condition_features
from .gene_features import GENE_COLUMNS, GENE_STAT_COLUMNS, build_gene_statistics

FEATURE_COLUMNS = GENE_COLUMNS + GENE_STAT_COLUMNS + CELL_COLUMNS + CELL_PC_COLUMNS + CONDITION_COLUMNS


def assemble_features(raw: pd.DataFrame, embedding: pd.DataFrame) -> pd.DataFrame:
    """拼接原读数、样本统计、PCA 坐标及条件指示值，各块索引必须一致。"""
    require(raw.index.is_unique and raw.index.equals(embedding.index), "原始特征与 PCA 坐标索引错配")
    genes = raw.loc[:, GENE_COLUMNS]
    cells = raw.loc[:, CELL_COLUMNS]
    result = pd.concat([
        genes, build_gene_statistics(genes), cells, embedding,
        build_condition_features(raw.cp_time, raw.cp_dose),
    ], axis=1)
    require(tuple(result.columns) == FEATURE_COLUMNS and len(FEATURE_COLUMNS) == 898
            and result.columns.is_unique, "特征名称、数量或顺序不符")
    require(result.index.equals(raw.index), "特征拼接打乱样本顺序")
    finite = np.isfinite(result.to_numpy())
    if not finite.all():
        row, col = np.argwhere(~finite)[0]
        raise ValueError(f"特征非有限值，sig_id={result.index[row]}，列={result.columns[col]}")
    return result


def fit_transform(raw_fit: pd.DataFrame) -> tuple[pd.DataFrame, Pipeline]:
    """为当前轮创建一个新转换器，返回 fit 的完整特征矩阵。"""
    pipeline, embedding = fit_cell_embedding(raw_fit.loc[:, CELL_COLUMNS])
    return assemble_features(raw_fit, embedding), pipeline


def transform(raw: pd.DataFrame, fitted_pipeline: Pipeline) -> pd.DataFrame:
    """生成验证集或后续推断数据的 898 个特征列。"""
    embedding = transform_cell_embedding(raw.loc[:, CELL_COLUMNS], fitted_pipeline)
    return assemble_features(raw, embedding)

"""按项目固定条件清单展开 5 列 0/1 指示。"""
import pandas as pd

from .splits import CONDITIONS

TIME, DOSE = "cp_time", "cp_dose"
CONDITION_COLUMNS = tuple(f"{name}_{value}" for name in (TIME, DOSE)
                          for value in CONDITIONS[name])


def build_condition_features(cp_time: pd.Series, cp_dose: pd.Series) -> pd.DataFrame:
    """固定组别全集，即使输入子集中缺某类也会输出该列。"""
    if not cp_time.index.equals(cp_dose.index):
        raise ValueError("时间和剂量的样本索引不一致")
    columns = {}
    for name, series in ((TIME, cp_time), (DOSE, cp_dose)):
        valid = series.isin(CONDITIONS[name])
        if not valid.all():
            sid = series.index[~valid][0]
            raise ValueError(f"实验条件不合法，sig_id={sid}，{name}={series.loc[sid]}")
        for value in CONDITIONS[name]:
            columns[f"{name}_{value}"] = series.eq(value).astype("uint8")
    return pd.DataFrame(columns, index=cp_time.index)

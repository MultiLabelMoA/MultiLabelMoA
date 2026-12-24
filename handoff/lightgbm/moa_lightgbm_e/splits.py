"""E 外层混合分折与内验覆盖保护，来源见证据清单。"""
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import random

import numpy as np
import pandas as pd

CONDITIONS = {"cp_type": ["trt_cp", "ctl_vehicle"], "cp_time": [24, 48, 72],
              "cp_dose": ["D1", "D2"]}

K = 5

CELLS = [f"{t}小时_{dose}" for t in CONDITIONS["cp_time"] for dose in CONDITIONS["cp_dose"]]

@dataclass
class Base:
    """所有样本表按 sig_id 对齐，药物表按 drug_id 对齐。"""
    records: pd.DataFrame
    labels: pd.DataFrame
    drugs: pd.DataFrame
    drug_labels: pd.DataFrame
    contributions: pd.DataFrame

def require(ok, message):
    if not ok:
        raise ValueError(message)

def condition_counts(records):
    cell = records.cp_time.astype(int).astype(str) + "小时_" + records.cp_dose
    return pd.crosstab(records.drug_id, cell).reindex(columns=CELLS, fill_value=0)

def aggregate(records, labels):
    """输入为已选定的处理记录。对不一致标签显式报错，防止静默吞掉差异。"""
    r = records[["drug_id", "cp_time", "cp_dose"]].copy()
    require(len(r) and labels.shape[1] and labels.columns.is_unique, "空表或重复标签列")
    for frame in (r, labels):
        require(frame.index.is_unique and not frame.index.hasnans, "样本编号重复或缺失")
    require(r.index.symmetric_difference(labels.index).empty, "特征与标签样本集合不一致")
    require(r.drug_id.notna().all() and r.drug_id.astype(str).str.strip().ne("").all(),
            "药物编号缺失")
    for col in ("cp_time", "cp_dose"):
        require(r[col].isin(CONDITIONS[col]).all(), f"未知实验条件 {col}")
    require(labels.isin([0, 1]).all().all(), "评分标签必须为零或一")
    y = labels.loc[r.index].astype("int8")
    r["阳性标签数"] = y.sum(axis=1)
    r["全零"] = r["阳性标签数"].eq(0).astype(int)

    group = y.groupby(r.drug_id)
    presence = group.max()
    # 先转宽整数再累加，避免高频药物记录数超过小整数范围。
    positive = y.astype("int64").groupby(r.drug_id).sum()
    drugs = group.size().to_frame("记录数").join(condition_counts(r))
    drugs["阳性标签数"] = presence.sum(axis=1)
    drugs["全零"] = drugs["阳性标签数"].eq(0).astype(int)

    require(drugs["记录数"].sum() == len(r), "聚合后行数不守恒")
    require(drugs[CELLS].sum(axis=1).eq(drugs["记录数"]).all(), "六格数量不守恒")
    require(positive.sum().equals(y.sum()), "阳性贡献总数不守恒")
    require(presence.mul(drugs["记录数"], axis=0).eq(positive).all().all(),
            "同药标签不一致，需重新讨论聚合规则")
    require(np.array_equal(presence.loc[r.drug_id].values, y.values), "标签回填核对失败")
    require(drugs["全零"].dot(drugs["记录数"]) == r["全零"].sum(), "全零记录不守恒")
    return Base(r, y, drugs, presence, positive)

def read_base(folder):
    """只用编号、处理条件及评分目标。以训练特征行序和评分表列序为准。"""
    def load(name, columns=None):
        frame = pd.read_csv(Path(folder) / f"{name}.csv", usecols=columns,
                            dtype={"sig_id": "str", "drug_id": "str"})
        require(frame.sig_id.notna().all() and frame.sig_id.str.strip().ne("").all(),
                f"{name} 样本编号为空")
        require(frame.sig_id.is_unique, f"{name} 样本编号重复")
        return frame.set_index("sig_id")

    x = load("train_features", ["sig_id", *CONDITIONS])
    drug = load("train_drug", ["sig_id", "drug_id"])
    y = load("train_targets_scored")
    for table in (drug, y):
        require(x.index.symmetric_difference(table.index).empty, "三张训练表样本集合不一致")
    require(x.cp_type.isin(CONDITIONS["cp_type"]).all(), "未知处理类型")
    idx = x.index[x.cp_type.eq("trt_cp")]
    return aggregate(x.loc[idx].join(drug), y.loc[idx])

GROUPED = ('C', 'D', 'D+')

SCHEMES = ('A', 'B', *GROUPED)

def validate(base, folds, scheme, k=K):
    """按样本编号重排折号。外来编号（含对照与测试）一律拒绝。"""
    require(scheme in SCHEMES, "未知划分方案")
    require(isinstance(k, int) and k >= 2, "折数必须至少为二")
    require(isinstance(folds, pd.Series), "折号必须是以样本编号为索引的序列")
    require(folds.index.is_unique, "样本重复分配")
    idx = base.records.index
    require(idx.symmetric_difference(folds.index).empty, "缺少样本或含有外来编号")
    require(pd.api.types.is_integer_dtype(folds) and not folds.isna().any(),
            "折号须为非空整数")
    require(set(folds) == set(range(1, k+1)), "折号越界或存在空折")
    aligned = folds.reindex(idx)
    if scheme in GROUPED:
        require(aligned.groupby(base.records.drug_id).nunique().eq(1).all(), "严格方案出现同药跨折")
    return aligned

def check_seed(seed):
    """限制在 NumPy 和 scikit-learn 都接受的整数范围，禁止隐式随机。"""
    require(isinstance(seed, Integral) and not isinstance(seed, bool)
            and 0 <= seed < 2**32, "随机方案需要显式传入 0 至 2³²−1 的整数种子")
    return int(seed)

LIMIT = 19

def split_units(labels, order_rng, tie_rng, k=K):
    """先打乱单位顺序，再做等比例一阶迭代分层。两类单位分别调用。"""
    n, width = labels.shape
    require(n>=k>=2 and labels.index.is_unique, "分层单位不足或编号重复")
    require(labels.isin([0,1]).all().all(), "分层目标必须为二元标签")
    order = order_rng.sample(range(n), n)
    y = labels.to_numpy(dtype=bool)[order]
    remaining = y.sum(axis=0)
    pending = np.ones(n, dtype=bool)
    loads = np.zeros(k, dtype=int)
    hits = np.zeros((k,width),dtype=int)
    result = np.zeros(n,dtype=int)

    def choose(options):
        if len(options)==1:
            return options[0]
        return options[tie_rng.randint(len(options))]

    # 各折目标相同，剩余需求最大等价于已经分配的阳性数最小。
    while pending.any():
        active = np.flatnonzero(remaining)
        if len(active):
            rare = active[remaining[active]==remaining[active].min()]
            target = choose(rare)
            batch = np.flatnonzero(pending & y[:,target])
        else:
            target = None
            batch = np.flatnonzero(pending)
        for row in batch:
            if target is None:
                possible = np.arange(k)
            else:
                col = hits[:,target]
                possible = np.flatnonzero(col==col.min())
            fold = choose(possible[loads[possible]==loads[possible].min()])
            loads[fold] += 1
            hits[fold] += y[row]
            remaining -= y[row]
            pending[row] = False
            result[order[row]] = fold+1
    require(loads.min()>0 and not remaining.any(), "分层未完成")
    return pd.Series(result,index=labels.index)

def parts(base):
    """同药评分标签已验证一致，药物二元向量等于同药标签列均值。"""
    count = base.records.drug_id.value_counts()
    regular = count[count<=LIMIT].index.sort_values()
    high = base.records.drug_id.isin(count[count>LIMIT].index)
    return base.drug_labels.loc[regular], base.labels.loc[high]

def hybrid_folds(base,seed):
    seed = check_seed(seed)
    order_rng, tie_rng = random.Random(seed), np.random.RandomState(seed)
    drugs,rows = parts(base)
    assignment = split_units(drugs,order_rng,tie_rng)
    records = split_units(rows,order_rng,tie_rng)
    folds = base.records.drug_id.map(assignment)
    folds.loc[records.index] = records
    require(folds.notna().all(), "存在未分配记录")
    # A 的通用编号检查允许外层同药，另行严格验证 E 的整药部分。
    folds = validate(base,folds.astype(int).rename("外层折号"),"A")
    seen = folds.groupby(base.records.drug_id).nunique()
    require(seen.loc[drugs.index].eq(1).all(),"不超过 19 条的药物跨折")
    return folds

METHODS = ("整药随机", "覆盖保护")

RATIO = 0.20

ROLES = ("实际拟合", "内部验证", "外层验证")

def split_pool(drug, labels, *, method, seed, ratio=RATIO):
    """返回以训练池 sig_id 为索引的内验布尔掩码。随机对照不读取标签。"""
    require(method in METHODS and 0 < ratio < 1, "内验方法或比例不合法")
    require(drug.index.is_unique and not drug.isna().any(), "训练池编号异常")
    codes, ids = pd.factorize(drug, sort=True)
    require(len(ids) >= 2, "训练池至少需要两种药物")
    weights = np.bincount(codes)
    target = int(np.clip(np.floor(len(drug)*ratio + 0.5), 1, len(drug)-1))
    rng = np.random.default_rng(check_seed(seed))
    order = rng.permutation(len(ids))
    selected = np.zeros(len(ids), dtype=bool)
    size = n_selected = 0
    protected = method == METHODS[1]
    if protected:
        require(labels.index.is_unique and labels.index.symmetric_difference(drug.index).empty,
                "须仅提供该轮训练池标签")
        y = labels.loc[drug.index].to_numpy()
        require(((y == 0) | (y == 1)).all(), "训练池标签须为二元值")
        # 同药标签一致性已经在基础表核对，这里再次检查池内的映射。
        first = np.unique(codes, return_index=True)[1]
        z = y[first].astype(bool)
        require(np.array_equal(z[codes], y), "训练池同药标签不一致")
        support = z.sum(axis=0)
        taken = np.zeros_like(support)
        quota = np.maximum(1, np.floor(support*ratio + .5).astype(int))
        quota = np.minimum(quota, np.maximum(support-1, 0))
        active = [np.flatnonzero(row) for row in z]

    def add(d, respect_quota=False):
        """先检查整药加入是否更接近目标，再检查该药全部标签的拟合支持。"""
        nonlocal size, n_selected
        if selected[d] or n_selected == len(ids)-1:
            return False
        if abs(size + weights[d] - target) >= abs(size - target):
            return False
        if protected:
            idx = active[d]
            ceiling = quota if respect_quota else support-1
            if np.any(taken[idx] >= ceiling[idx]):
                return False
            taken[idx] += 1
        selected[d] = True
        n_selected += 1
        size += weights[d]
        return True

    if protected:
        # 先照顾支持药物少的标签。共现标签须同时满足保护约束。
        cols = rng.permutation(np.flatnonzero(support >= 2))
        for j in cols[np.argsort(support[cols], kind="stable")]:
            if taken[j] == 0:
                for d in order[z[order,j]]:
                    if add(d):
                        break

    # 两种方法使用同一初始药物乱序。保护法先遵守软配额，再放宽配额补足容量。
    for soft in ([True, False] if protected else [False]):
        for d in order:
            if size >= target:
                break
            add(d, soft)
    # 小训练池可能所有单药都超过目标容量两倍，选最小可行整药。
    if not selected.any():
        for d in order[np.argsort(weights[order], kind="stable")]:
            if not protected or np.all(support[active[d]] > 1):
                selected[d] = True
                break
    require(0 < selected.sum() < len(ids), "不存在符合拟合阳性保护的非空内验集")
    return pd.Series(selected[codes], index=drug.index, name="是否内验")

def make_roles(base, fold, number, *, method, seed, ratio=RATIO):
    """先排除本轮外验记录，再向内验算法传入训练池。折号须先通过 validate。"""
    require(fold.index.equals(base.records.index) and fold.eq(number).any(), "外验折号异常")
    ids = fold.index[fold.ne(number)]
    labels = base.labels.loc[ids] if method == METHODS[1] else None
    mask = split_pool(base.records.loc[ids, "drug_id"], labels, method=method, seed=seed, ratio=ratio)
    roles = pd.Series(ROLES[2], index=fold.index, dtype="str")
    roles.loc[ids] = np.where(mask, ROLES[1], ROLES[0])
    return roles

def seed_for(seed, number):
    """各方案和两种内验方法共享同一轮的子种子，独立于外层随机数流。"""
    return int(np.random.SeedSequence([seed,number,5]).generate_state(1)[0])

METHOD = "覆盖保护"

VALUES = ("fit","internal_val","outer_val")

MAP = dict(zip(ROLES,VALUES))

#!/usr/bin/env python3
"""make_folds.py -- Kaggle MoA (Mechanisms of Action) 数据清洗与五折交叉验证划分.

本脚本独立运行、结果可复现, 为后续特征工程 (B 模块) 与模型训练 (C 模块) 产出
样本级五折划分文件:

    data/processed/folds_drug_group.csv   方案 A: 严格按 drug_id 分组的五折
    data/processed/folds_random.csv       方案 B: 按记录随机的五折 (对照)
    data/processed/trt_targets_scored.csv    处理组 206 维评分标签
    data/processed/trt_targets_nonscored.csv 处理组 402 维非评分辅助标签
    data/processed/ctl_samples.csv           溶剂对照组样本清单
    data/processed/fold_audit_report.md      审计报告

用法:
    python src/make_folds.py

数据目录自动探测 (也可用环境变量 MOA_DATA_DIR 指定):
    <root>/data, <root>/raw, <root>/data/raw, <root>, <root>/lish-moa, <root>/input

设计要点
--------
* 只对 ``cp_type == 'trt_cp'`` 的样本划分交叉验证; 溶剂对照组单独导出。
* 方案 A 的硬约束是 drug_id 整组不跨折。sklearn 的 ``StratifiedGroupKFold`` 不支持
  多标签目标, 因此先把每个药物组压缩成一个"药物级主标签" (组内出现次数最多的
  机制; 并列时取全局更稀有的机制, 以便稀有标签也被分散), 用 ``StratifiedGroupKFold``
  得到满足分组约束的初始划分, 再对整组做确定性的贪心搬移, 同时优化折间样本量
  与 206 个标签的阳性分布。全过程只搬整组, 因此不会破坏 drug_id 隔离。
* 方案 B 在完全相同的样本集上按记录随机五折, 用于量化"药物泄漏"的影响。
* 每轮 (round_k) 的角色: outer_fold==k -> outer_val; outer_fold==(k+1)%5 ->
  internal_val; 其余 3 折 -> fit。外层折按 drug_id 隔离后, 三集合天然零重叠。
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedGroupKFold

# --------------------------------------------------------------------------- #
# 1. 全局配置
# --------------------------------------------------------------------------- #
SEED = 42
N_SPLITS = 5
ROUNDS = tuple(range(N_SPLITS))

ROLE_FIT = "fit"
ROLE_INTERNAL = "internal_val"
ROLE_OUTER = "outer_val"
ROLES = (ROLE_FIT, ROLE_INTERNAL, ROLE_OUTER)

N_SCORED = 206
N_NONSCORED = 402
N_FEATURES = 772

TREATMENT = "trt_cp"
CONTROL = "ctl_vehicle"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

RAW_FILES = {
    "features": "train_features.csv",
    "scored": "train_targets_scored.csv",
    "nonscored": "train_targets_nonscored.csv",
    "drug": "train_drug.csv",
}

# 可在此硬编码数据目录; 留空则自动探测。环境变量 MOA_DATA_DIR 优先级更高。
DATA_DIR_OVERRIDE: str | None = None

# 贪心优化的搜索预算 (只影响方案 A 的折内平衡, 不影响可复现性)
REFINE_MAX_PASSES = 40
REFINE_TOL = 1e-12

try:  # 可选依赖: 安装后方案 B 使用多标签分层
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

    HAVE_ITERSTRAT = True
except Exception:  # noqa: BLE001 - 任何导入失败都退回 KFold
    MultilabelStratifiedKFold = None  # type: ignore[assignment]
    HAVE_ITERSTRAT = False


# --------------------------------------------------------------------------- #
# 2. 基础工具
# --------------------------------------------------------------------------- #
def resolve_data_dir() -> Path:
    """按约定顺序探测原始数据目录, 返回包含全部 4 个原始文件的目录。"""
    candidates: list[Path] = []
    for raw in (os.environ.get("MOA_DATA_DIR"), DATA_DIR_OVERRIDE):
        if raw:
            candidates.append(Path(raw))
    candidates.extend(
        [
            PROJECT_ROOT / "data",
            PROJECT_ROOT / "raw",
            PROJECT_ROOT / "data" / "raw",
            PROJECT_ROOT,
            PROJECT_ROOT / "lish-moa",
            PROJECT_ROOT / "input",
        ]
    )
    tried: list[str] = []
    for cand in candidates:
        cand = cand.expanduser()
        tried.append(str(cand))
        if all((cand / name).is_file() for name in RAW_FILES.values()):
            return cand.resolve()
    raise FileNotFoundError(
        "未能找到包含全部 4 个原始 CSV 的数据目录。已尝试:\n  "
        + "\n  ".join(tried)
        + "\n请把数据放到 <root>/data/ 或设置环境变量 MOA_DATA_DIR。"
    )


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def env_fingerprint() -> list[tuple[str, str]]:
    import scipy
    import sklearn

    return [
        ("Python", platform.python_version()),
        ("platform", platform.platform()),
        ("numpy", np.__version__),
        ("pandas", pd.__version__),
        ("scipy", scipy.__version__),
        ("scikit-learn", sklearn.__version__),
        ("iterative-strat", "已安装" if HAVE_ITERSTRAT else "未安装 (方案 B 回退 KFold)"),
    ]


class Reporter:
    """同时向终端与 Markdown 报告收集行。"""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def table(self, header: list[str], rows: list[list[object]], align: str | None = None) -> None:
        """输出 Markdown 表格 (终端同样打印)。"""
        cells = [[str(c) for c in header]] + [[str(c) for c in row] for row in rows]
        widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
        if align is None:
            align = "l" + "r" * (len(header) - 1)

        def fmt(row: list[str]) -> str:
            parts = []
            for i, cell in enumerate(row):
                if align[i] == "r":
                    parts.append(cell.rjust(widths[i]))
                else:
                    parts.append(cell.ljust(widths[i]))
            return "| " + " | ".join(parts) + " |"

        sep_parts = []
        for i, w in enumerate(widths):
            if align[i] == "r":
                sep_parts.append("-" * max(w - 1, 2) + ":")
            else:
                sep_parts.append(":" + "-" * max(w - 1, 2))
        self("| " + " | ".join(h.ljust(w) for h, w in zip(header, widths)) + " |")
        self("|" + "|".join(sep_parts) + "|")
        for row in rows:
            self(fmt([str(c) for c in row]))

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def require(condition: bool, message: str) -> None:
    """带可读信息的断言。"""
    if not condition:
        raise AssertionError(message)


# --------------------------------------------------------------------------- #
# 3. 读取与核对原始数据
# --------------------------------------------------------------------------- #
def load_raw(data_dir: Path) -> dict[str, pd.DataFrame]:
    print(f"[load] 数据目录: {data_dir}")
    frames = {
        "features": pd.read_csv(data_dir / RAW_FILES["features"]),
        "scored": pd.read_csv(data_dir / RAW_FILES["scored"]),
        "nonscored": pd.read_csv(data_dir / RAW_FILES["nonscored"]),
        "drug": pd.read_csv(data_dir / RAW_FILES["drug"]),
    }
    for key, df in frames.items():
        print(f"[load] {RAW_FILES[key]:<32} shape={df.shape}")
    return frames


def validate_raw(frames: dict[str, pd.DataFrame]) -> dict[str, object]:
    """严格执行完整性 / 对齐 / 取值域断言, 返回核对摘要。"""
    features = frames["features"]
    scored = frames["scored"]
    nonscored = frames["nonscored"]
    drug = frames["drug"]

    for key, df in frames.items():
        require("sig_id" in df.columns, f"{key} 表缺少 sig_id 列")
        require(df["sig_id"].notna().all(), f"{key} 表 sig_id 存在缺失")
        require(df["sig_id"].is_unique, f"{key} 表 sig_id 存在重复")
        require(not df.isna().any().any(), f"{key} 表存在 NaN 缺失值")

    # 四张表样本顺序必须完全一致
    ref = features["sig_id"].to_numpy()
    for key in ("scored", "nonscored", "drug"):
        require(
            np.array_equal(ref, frames[key]["sig_id"].to_numpy()),
            f"features 与 {key} 表的 sig_id 顺序不一致",
        )
    n_total = len(ref)

    # 标签列数量与取值域
    scored_cols = [c for c in scored.columns if c != "sig_id"]
    nonscored_cols = [c for c in nonscored.columns if c != "sig_id"]
    require(len(scored_cols) == N_SCORED, f"评分标签列应为 {N_SCORED}, 实际 {len(scored_cols)}")
    require(
        len(nonscored_cols) == N_NONSCORED,
        f"非评分标签列应为 {N_NONSCORED}, 实际 {len(nonscored_cols)}",
    )
    for name, cols, tbl in (
        ("评分标签", scored_cols, scored),
        ("非评分标签", nonscored_cols, nonscored),
    ):
        values = np.unique(tbl[cols].to_numpy())
        require(
            np.array_equal(values, np.array([0, 1])),
            f"{name}取值应严格属于 {{0, 1}}, 实际出现 {values[:10]}",
        )

    # 特征矩阵
    feat_cols = [c for c in features.columns if c.startswith("g-")]
    require(len(feat_cols) == N_FEATURES, f"特征列应为 {N_FEATURES}, 实际 {len(feat_cols)}")
    require(not features[feat_cols].isna().any().any(), "特征矩阵存在 NaN")

    # 分组字段
    cp_types = set(features["cp_type"].unique().tolist())
    require(
        cp_types == {TREATMENT, CONTROL},
        f"cp_type 取值应仅为 {TREATMENT}/{CONTROL}, 实际 {cp_types}",
    )
    require(drug["drug_id"].notna().all(), "drug_id 存在缺失")
    require((drug["drug_id"].astype(str).str.len() > 0).all(), "drug_id 存在空字符串")

    return {
        "n_total": n_total,
        "scored_cols": scored_cols,
        "nonscored_cols": nonscored_cols,
        "feat_cols": feat_cols,
    }


def align_tables(frames: dict[str, pd.DataFrame], meta: dict[str, object]) -> pd.DataFrame:
    """以 sig_id 为主键做显式对齐 (merge + validate), 并复核顺序一致。"""
    features = frames["features"]
    base = features[["sig_id", "cp_type", "cp_time", "cp_dose"]].copy()
    base["cp_time"] = base["cp_time"].astype(int)

    drug = frames["drug"][["sig_id", "drug_id"]]
    merged = base.merge(drug, on="sig_id", how="inner", validate="one_to_one")
    require(len(merged) == len(base), "特征表与药物表对齐后行数变化")
    require(
        np.array_equal(merged["sig_id"].to_numpy(), base["sig_id"].to_numpy()),
        "特征表与药物表对齐后顺序变化",
    )

    for key in ("scored", "nonscored"):
        probe = merged[["sig_id"]].merge(
            frames[key][["sig_id"]], on="sig_id", how="inner", validate="one_to_one"
        )
        require(len(probe) == len(merged), f"与 {key} 表按 sig_id 对齐后行数变化")

    merged["drug_id"] = merged["drug_id"].astype(str)
    return merged


# --------------------------------------------------------------------------- #
# 4. 方案 A: 严格按 drug_id 分组
# --------------------------------------------------------------------------- #
def drug_level_profile(drug_ids: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把样本级标签聚合到药物组级, 返回 (组名, 样本->组索引, 组标签计数, 组样本数)。"""
    groups, inverse = np.unique(drug_ids, return_inverse=True)
    counts = np.zeros((len(groups), y.shape[1]), dtype=np.int32)
    np.add.at(counts, inverse, y)
    sizes = np.bincount(inverse, minlength=len(groups))
    return groups, inverse, counts, sizes


def primary_label_of_groups(counts: np.ndarray, global_pos: np.ndarray) -> np.ndarray:
    """每个药物组的"主标签": 组内出现次数最多的机制; 并列时取全局更稀有者。

    全零组记为 -1 (独立类别), 这样 SGKF 会把"无阳性机制"的组也均匀铺开。
    """
    primary = np.full(len(counts), -1, dtype=np.int32)
    for i in range(len(counts)):
        row = counts[i]
        peak = int(row.max())
        if peak == 0:
            continue
        tied = np.flatnonzero(row == peak)
        primary[i] = int(tied[np.argmin(global_pos[tied])])
    return primary


def stratified_group_split(
    drug_ids: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    inverse: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """用 StratifiedGroupKFold 生成组级初始折号 (多标签目标先降维为主标签)。"""
    global_pos = y.sum(axis=0)
    primary = primary_label_of_groups(counts, global_pos)
    y_class = primary[inverse]

    fold_of_group = np.full(len(groups), -1, dtype=int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        for fold, (_, valid_idx) in enumerate(splitter.split(np.zeros(len(drug_ids)), y_class, groups=drug_ids)):
            fold_of_group[inverse[valid_idx]] = fold
    require((fold_of_group >= 0).all(), "StratifiedGroupKFold 未覆盖全部药物组")

    notes = {
        "n_primary_classes": int(len(np.unique(primary))),
        "n_groups_without_positive": int((primary == -1).sum()),
        "warnings": [str(w.message) for w in caught][:5],
    }
    return fold_of_group, primary, notes


class FoldObjective:
    """折间样本量 + 206 个标签阳性分布的联合偏差, 以 SGKF 初始解归一化。

        J = Σ_f (n_f - n̄)² / n̄                       <- 折样本量偏差
          + Σ_l Σ_f (p_lf - P_l/5)² / (P_l/5 + 1)     <- 标签阳性偏差 (稀有标签影响有界)

    归一化让两项在初始解处都约等于 1, 从而以相同权重参与权衡; 分母 +1 避免
    只有 1 个阳性的稀有机制 (其偏差无论怎么分都无法消除) 主导搜索方向。
    """

    def __init__(self, counts: np.ndarray, sizes: np.ndarray, fold: np.ndarray) -> None:
        self.n_bar = float(sizes.sum()) / N_SPLITS
        fold_size, fold_pos = fold_statistics(counts, sizes, fold)
        self.target = fold_pos.sum(axis=0) / N_SPLITS
        self.weight = self.target + 1.0
        self.scale_size = max(float(((fold_size - self.n_bar) ** 2).sum() / self.n_bar), 1e-12)
        self.scale_lab = max(float((((fold_pos - self.target) ** 2) / self.weight).sum()), 1e-12)

    def value(self, fold_size: np.ndarray, fold_pos: np.ndarray) -> float:
        size_term = float(((fold_size - self.n_bar) ** 2).sum() / self.n_bar / self.scale_size)
        label_term = float((((fold_pos - self.target) ** 2) / self.weight).sum() / self.scale_lab)
        return size_term + label_term


def fold_statistics(
    counts: np.ndarray, sizes: np.ndarray, fold: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    fold_size = np.bincount(fold, weights=sizes, minlength=N_SPLITS).astype(float)
    fold_pos = np.zeros((N_SPLITS, counts.shape[1]), dtype=float)
    np.add.at(fold_pos, fold, counts.astype(float))
    return fold_size, fold_pos


def local_search_groups(
    counts: np.ndarray,
    sizes: np.ndarray,
    fold: np.ndarray,
    group_names: np.ndarray,
    objective: FoldObjective,
) -> tuple[np.ndarray, int]:
    """整组贪心搬移: 只接受严格降低目标函数的移动, 因此必然终止。

    组内样本永远同进同退, 所以 drug_id 隔离不会被破坏。
    """
    fold = fold.copy()
    fold_size, fold_pos = fold_statistics(counts, sizes, fold)
    n_bar, target, weight = objective.n_bar, objective.target, objective.weight
    scale_size, scale_lab = objective.scale_size, objective.scale_lab
    order = np.lexsort((group_names.astype(str), -sizes))  # 大组优先, 组名作稳定次序
    n_moves = 0

    for _ in range(REFINE_MAX_PASSES):
        moved_this_pass = 0
        for gi in order:
            cur = int(fold[gi])
            size = float(sizes[gi])
            vec = counts[gi].astype(float)

            # 样本量项增量: 2*s*(a_f - a_c) + 2*s²
            a = fold_size - n_bar
            delta_size = (2.0 * size * (a - a[cur]) + 2.0 * size * size) / n_bar / scale_size

            # 标签项增量 (平方项相互抵消): 2*Σ v²/w + 2*Σ v*(P_c - P_f)/w
            delta_lab = (
                2.0 * (vec**2 / weight).sum()
                + 2.0 * (((fold_pos[cur] - fold_pos) / weight) @ vec)
            ) / scale_lab

            delta = delta_size + delta_lab
            delta[cur] = np.inf  # 原地不动无意义
            best = int(np.argmin(delta))
            if delta[best] < -REFINE_TOL:
                fold_size[cur] -= size
                fold_size[best] += size
                fold_pos[cur] -= vec
                fold_pos[best] += vec
                fold[gi] = best
                n_moves += 1
                moved_this_pass += 1
        if moved_this_pass == 0:
            break
    return fold, n_moves


def rebuild_groups(
    counts: np.ndarray,
    sizes: np.ndarray,
    group_names: np.ndarray,
    objective: FoldObjective,
) -> np.ndarray:
    """从空折出发, 按药物组样本量降序逐个放入当前目标函数最优的折。"""
    n_bar, target, weight = objective.n_bar, objective.target, objective.weight
    scale_size, scale_lab = objective.scale_size, objective.scale_lab
    fold = np.full(len(sizes), -1, dtype=int)
    fold_size = np.zeros(N_SPLITS, dtype=float)
    fold_pos = np.zeros((N_SPLITS, counts.shape[1]), dtype=float)
    order = np.lexsort((group_names.astype(str), -sizes))

    for gi in order:
        size = float(sizes[gi])
        vec = counts[gi].astype(float)
        delta_size = (2.0 * size * (fold_size - n_bar) + size * size) / n_bar / scale_size
        delta_lab = (
            2.0 * (vec**2 / weight).sum()
            + 2.0 * (((fold_pos - target) / weight) @ vec)
        ) / scale_lab
        best = int(np.argmin(delta_size + delta_lab))
        fold[gi] = best
        fold_size[best] += size
        fold_pos[best] += vec
    return fold


def optimise_group_folds(
    counts: np.ndarray,
    sizes: np.ndarray,
    init_fold: np.ndarray,
    group_names: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    """多起点整组优化: SGKF 初始解 + 贪心重建解, 各自局部搜索后取目标更优者。"""
    objective = FoldObjective(counts, sizes, init_fold)
    fold_size0, fold_pos0 = fold_statistics(counts, sizes, init_fold)
    j_init = objective.value(fold_size0, fold_pos0)

    cand_a, moves_a = local_search_groups(counts, sizes, init_fold, group_names, objective)
    fs_a, fp_a = fold_statistics(counts, sizes, cand_a)
    j_a = objective.value(fs_a, fp_a)

    cand_b, moves_b = local_search_groups(
        counts, sizes, rebuild_groups(counts, sizes, group_names, objective), group_names, objective
    )
    fs_b, fp_b = fold_statistics(counts, sizes, cand_b)
    j_b = objective.value(fs_b, fp_b)

    if j_b < j_a:
        best, moves, j_best, fs, fp = cand_b, moves_b, j_b, fs_b, fp_b
        source = "贪心重建 + 局部搜索"
    else:
        best, moves, j_best, fs, fp = cand_a, moves_a, j_a, fs_a, fp_a
        source = "SGKF + 局部搜索"

    stats = {
        "objective_init": j_init,
        "objective_sgkf": j_a,
        "objective_rebuild": j_b,
        "objective_final": j_best,
        "n_moves": moves,
        "source": source,
        "fold_size": fs.astype(int),
        "fold_pos_total": fp.sum(axis=1).astype(int),
    }
    return best, stats


def build_scheme_a(
    trt: pd.DataFrame, y: np.ndarray, reporter: Reporter
) -> tuple[np.ndarray, dict[str, object]]:
    drug_ids = trt["drug_id"].to_numpy()
    groups, inverse, counts, sizes = drug_level_profile(drug_ids, y)
    reporter(f"  - 药物组数: {len(groups)}, 最大组 {int(sizes.max())} 条, 最小组 {int(sizes.min())} 条")

    fold_of_group, _primary, notes = stratified_group_split(drug_ids, y, groups, inverse, counts)
    reporter(f"  - StratifiedGroupKFold 初始划分完成 (主标签类别数 {notes['n_primary_classes']})")
    for msg in notes["warnings"]:
        reporter(f"    · sklearn 提示: {msg}")

    fold_of_group, stats = optimise_group_folds(counts, sizes, fold_of_group, groups)
    reporter(
        "  - 整组平衡 ({src}): 局部搬移 {moves} 次, 目标函数 {init:.6f} -> SGKF {a:.6f} / "
        "重建 {b:.6f} -> 采用 {final:.6f}".format(
            src=stats["source"],
            moves=stats["n_moves"],
            init=stats["objective_init"],
            a=stats["objective_sgkf"],
            b=stats["objective_rebuild"],
            final=stats["objective_final"],
        )
    )
    reporter("  - 折样本量: {sizes}".format(sizes=stats["fold_size"].tolist()))

    outer_fold = fold_of_group[inverse]
    require((outer_fold >= 0).all(), "方案 A 存在未分配折号的样本")

    # 硬约束: 任何 drug_id 不得跨折
    span = pd.DataFrame({"drug_id": drug_ids, "fold": outer_fold}).groupby("drug_id")["fold"].nunique()
    require(int(span.max()) == 1, "方案 A 出现 drug_id 跨折, 违反硬约束")

    stats["notes"] = notes
    return outer_fold, stats


# --------------------------------------------------------------------------- #
# 5. 方案 B: 按记录随机
# --------------------------------------------------------------------------- #
def build_scheme_b(y: np.ndarray) -> tuple[np.ndarray, str]:
    n = len(y)
    outer_fold = np.full(n, -1, dtype=int)
    if HAVE_ITERSTRAT:
        splitter = MultilabelStratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        for fold, (_, valid_idx) in enumerate(splitter.split(np.zeros(n), y)):
            outer_fold[valid_idx] = fold
        method = "MultilabelStratifiedKFold (iterstrat)"
    else:
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        for fold, (_, valid_idx) in enumerate(splitter.split(np.zeros(n))):
            outer_fold[valid_idx] = fold
        method = "KFold (iterstrat 不可用, 按规范回退)"
    require((outer_fold >= 0).all(), "方案 B 存在未分配折号的样本")
    return outer_fold, method


# --------------------------------------------------------------------------- #
# 6. 角色分配与输出
# --------------------------------------------------------------------------- #
def assign_rounds(outer_fold: np.ndarray) -> dict[str, np.ndarray]:
    """第 k 轮: 折 k 为 outer_val, 折 (k+1)%5 为 internal_val, 其余为 fit。"""
    roles: dict[str, np.ndarray] = {}
    for k in ROUNDS:
        col = np.full(len(outer_fold), ROLE_FIT, dtype=object)
        col[outer_fold == k] = ROLE_OUTER
        col[outer_fold == (k + 1) % N_SPLITS] = ROLE_INTERNAL
        roles[f"round_{k}"] = col.astype(str)
    return roles


def make_fold_frame(trt: pd.DataFrame, outer_fold: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "sig_id": trt["sig_id"].to_numpy(),
            "drug_id": trt["drug_id"].to_numpy(),
            "cp_time": trt["cp_time"].to_numpy(),
            "cp_dose": trt["cp_dose"].to_numpy(),
            "outer_fold": outer_fold,
        }
    )
    for name, col in assign_rounds(outer_fold).items():
        out[name] = col
    return out


def validate_fold_frame(df: pd.DataFrame, label: str) -> None:
    expected = ["sig_id", "drug_id", "cp_time", "cp_dose", "outer_fold"] + [
        f"round_{k}" for k in ROUNDS
    ]
    require(list(df.columns) == expected, f"{label} 列名/顺序不符合规范: {list(df.columns)}")
    require(df["sig_id"].is_unique, f"{label} 中 sig_id 重复")
    require(set(df["outer_fold"].unique()) == set(ROUNDS), f"{label} outer_fold 取值异常")
    for k in ROUNDS:
        values = set(df[f"round_{k}"].unique())
        require(values <= set(ROLES), f"{label} round_{k} 出现非法角色 {values - set(ROLES)}")
        counts = df[f"round_{k}"].value_counts()
        require(len(counts) == 3, f"{label} round_{k} 未同时包含三种角色")


# --------------------------------------------------------------------------- #
# 7. 审计
# --------------------------------------------------------------------------- #
def label_names_without_positive(y: np.ndarray, mask: np.ndarray, cols: list[str]) -> list[str]:
    positives = y[mask].sum(axis=0)
    return [cols[i] for i in np.flatnonzero(positives == 0)]


def audit(
    reporter: Reporter,
    *,
    meta: dict[str, object],
    trt: pd.DataFrame,
    ctl: pd.DataFrame,
    y: np.ndarray,
    fold_a: pd.DataFrame,
    fold_b: pd.DataFrame,
    scheme_b_method: str,
    scheme_a_stats: dict[str, object],
    data_dir: Path,
    elapsed: float,
) -> dict[str, object]:
    scored_cols: list[str] = meta["scored_cols"]  # type: ignore[assignment]
    n_total = int(meta["n_total"])

    reporter("# Kaggle MoA 五折交叉验证划分审计报告")
    reporter()
    reporter(f"- 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    reporter(f"- 数据目录: `{data_dir}`")
    reporter(f"- 随机种子: `SEED = {SEED}`; 折数: `{N_SPLITS}`")
    reporter(f"- 方案 B 划分器: {scheme_b_method}")
    reporter()
    reporter("## 0. 运行环境")
    reporter()
    reporter.table(["组件", "版本"], [[k, v] for k, v in env_fingerprint()], align="ll")
    reporter()

    # ---- 1. 数据清洗核对 ----
    reporter("## 1. 数据清洗核对")
    reporter()
    all_zero = int((y.sum(axis=1) == 0).sum())
    reporter.table(
        ["项目", "数值"],
        [
            ["原始总样本数", f"{n_total:,}"],
            ["处理组 trt_cp 样本数", f"{len(trt):,}"],
            ["对照组 ctl_vehicle 样本数", f"{len(ctl):,}"],
            ["处理组中 206 标签全零样本数", f"{all_zero:,} ({all_zero / len(trt):.2%})"],
            ["独立 drug_id 总数 (全表)", f"{pd.concat([trt['drug_id'], ctl['drug_id']]).nunique():,}"],
            ["处理组独立 drug_id 数", f"{trt['drug_id'].nunique():,}"],
            ["对照组独立 drug_id 数", f"{ctl['drug_id'].nunique():,}"],
            ["评分标签列数", f"{len(scored_cols)}"],
            ["非评分标签列数", f"{len(meta['nonscored_cols'])}"],
            ["特征列数", f"{len(meta['feat_cols'])}"],
        ],
    )
    reporter()
    reporter(
        f"处理组与对照组样本数之和 {len(trt) + len(ctl):,} 等于原始总样本数 {n_total:,}, "
        "四张表按 sig_id 严格对齐且无缺失值, 标签取值域均为 {0, 1}。"
    )
    reporter()
    reporter(
        f"处理组中 206 个评分标签全为 0 的 {all_zero:,} 条记录被判定为有效样本并全部保留"
        f" (占处理组 {all_zero / len(trt):.2%}), 它们同时参与五折划分。"
    )
    allzero_mask = y.sum(axis=1) == 0
    per_fold_allzero = [
        int(((fold_a["outer_fold"].to_numpy() == f) & allzero_mask).sum()) for f in ROUNDS
    ]
    require(sum(per_fold_allzero) == all_zero, "全零样本在五折划分中出现丢失")
    reporter(f"全零样本在折 0~4 中的分布: {per_fold_allzero}, 合计 {sum(per_fold_allzero):,} 条, 无丢失。")
    reporter()

    # ---- 2. 零泄漏断言 ----
    reporter("## 2. 方案 A (drug_id 分组) 零泄漏断言")
    reporter()
    leak_rows = []
    for k in ROUNDS:
        col = f"round_{k}"
        role = fold_a[col]
        fit_ids = set(fold_a.loc[role == ROLE_FIT, "drug_id"])
        int_ids = set(fold_a.loc[role == ROLE_INTERNAL, "drug_id"])
        out_ids = set(fold_a.loc[role == ROLE_OUTER, "drug_id"])
        pairs = {
            "fit ∩ internal_val": len(fit_ids & int_ids),
            "fit ∩ outer_val": len(fit_ids & out_ids),
            "internal_val ∩ outer_val": len(int_ids & out_ids),
        }
        require(all(v == 0 for v in pairs.values()), f"round_{k} 存在 drug_id 泄漏: {pairs}")
        leak_rows.append([f"round_{k}"] + list(pairs.values()) + ["0 (通过)"])
    reporter.table(
        ["轮次", "fit∩internal_val", "fit∩outer_val", "internal_val∩outer_val", "断言"],
        leak_rows,
    )
    reporter()
    reporter("全部 5 轮的三集合两两 drug_id 交集均为 0, 断言通过。")
    reporter()

    # ---- 3. 随机对照重叠率 ----
    reporter("## 3. 方案 B (随机划分) 药物重叠率对照")
    reporter()
    reporter(
        "统计口径: 当轮 `outer_val` 样本中, 其 `drug_id` 能在同一轮的 `fit` 或 `internal_val` "
        "里找到同组样本的记录占比。方案 A 该比例恒为 0。"
    )
    reporter()
    overlap_rows = []
    for k in ROUNDS:
        col = f"round_{k}"
        role = fold_b[col]
        outer = fold_b.loc[role == ROLE_OUTER]
        seen_ids = set(fold_b.loc[role != ROLE_OUTER, "drug_id"])
        hit = outer["drug_id"].isin(seen_ids)
        frac = float(hit.mean()) if len(outer) else 0.0
        overlap_rows.append(
            [
                f"round_{k}",
                f"{len(outer):,}",
                f"{outer['drug_id'].nunique():,}",
                f"{int(hit.sum()):,}",
                f"{frac:.2%}",
            ]
        )
    reporter.table(
        ["轮次", "outer_val 样本数", "outer_val 独立 drug_id", "存在同组样本的记录数", "重叠比例"],
        overlap_rows,
    )
    reporter()

    # ---- 4. 逐轮样本量与缺失标签 ----
    reporter("## 4. 方案 A 逐轮样本量与 fit 集缺失阳性标签")
    reporter()
    size_rows = []
    missing_by_round: dict[str, list[str]] = {}
    for k in ROUNDS:
        col = f"round_{k}"
        role = fold_a[col]
        n_fit = int((role == ROLE_FIT).sum())
        n_int = int((role == ROLE_INTERNAL).sum())
        n_out = int((role == ROLE_OUTER).sum())
        require(n_fit + n_int + n_out == len(fold_a), f"round_{k} 三种角色样本数之和异常")
        missing = label_names_without_positive(y, (role == ROLE_FIT).to_numpy(), scored_cols)
        missing_by_round[col] = missing
        size_rows.append(
            [f"round_{k}", f"{n_fit:,}", f"{n_int:,}", f"{n_out:,}", len(missing)]
        )
    reporter.table(
        ["轮次", "fit", "internal_val", "outer_val", "fit 中零阳性标签数"],
        size_rows,
    )
    reporter()
    reporter("fit 集中阳性样本数为 0 的机制名称:")
    reporter()
    for k in ROUNDS:
        col = f"round_{k}"
        missing = missing_by_round[col]
        if missing:
            reporter(f"- **{col}** ({len(missing)} 个): " + ", ".join(f"`{m}`" for m in missing))
        else:
            reporter(f"- **{col}**: 无 (206 个机制在 fit 集中均至少 1 个阳性样本)")
    reporter()

    # ---- 5. 折级平衡诊断 ----
    reporter("## 5. 方案 A 折级平衡诊断")
    reporter()
    fold_size_a = np.asarray(scheme_a_stats["fold_size"])
    reporter(
        "多起点整组优化 (以 SGKF 初始解归一化): 初始目标 {init:.6f}; "
        "SGKF + 局部搜索 {a:.6f}; 贪心重建 + 局部搜索 {b:.6f}; "
        "采用 **{src}**, 最终目标 {final:.6f} (局部搬移 {moves} 次)。".format(
            init=scheme_a_stats["objective_init"],
            a=scheme_a_stats["objective_sgkf"],
            b=scheme_a_stats["objective_rebuild"],
            src=scheme_a_stats["source"],
            final=scheme_a_stats["objective_final"],
            moves=scheme_a_stats["n_moves"],
        )
    )
    reporter(
        "最终各折样本量 {sizes} (极差 {spread} 条, 占单折均值的 {rel:.3%})。".format(
            sizes=[int(v) for v in fold_size_a],
            spread=int(fold_size_a.max() - fold_size_a.min()),
            rel=(fold_size_a.max() - fold_size_a.min()) / (len(fold_a) / N_SPLITS),
        )
    )
    reporter()
    span = fold_a.groupby("drug_id")["outer_fold"].nunique()
    reporter(
        f"分组完整性: {fold_a['drug_id'].nunique():,} 个 drug_id 中跨折的数量为 "
        f"{int((span > 1).sum())} 个 (硬约束要求为 0)。"
    )
    reporter()
    reporter("### 5.1 各折规模与阳性总量")
    reporter()
    balance_rows = []
    fold_a_only = fold_a["outer_fold"].to_numpy()
    for f in ROUNDS:
        m = fold_a_only == f
        pos = y[m].sum(axis=0)
        balance_rows.append(
            [
                f"折 {f}",
                f"{int(m.sum()):,}",
                f"{fold_a.loc[m, 'drug_id'].nunique():,}",
                f"{int(pos.sum()):,}",
                f"{int((pos == 0).sum())}",
            ]
        )
    reporter.table(["折号", "样本数", "药物组数", "阳性总数", "零阳性标签数"], balance_rows)
    reporter()

    reporter("### 5.2 标签级阳性平衡 (206 个机制)")
    reporter()
    per_fold_pos = np.stack([y[fold_a_only == f].sum(axis=0) for f in ROUNDS])  # 5 x 206
    totals = per_fold_pos.sum(axis=0)
    spread_rows = []
    for thr in (5, 10, 20, 50):
        sel = totals >= thr
        if not sel.any():
            continue
        rel_spread = (per_fold_pos.max(axis=0) - per_fold_pos.min(axis=0))[sel] / (
            totals[sel] / N_SPLITS
        )
        spread_rows.append(
            [
                f"总阳性 ≥ {thr}",
                f"{int(sel.sum())}",
                f"{np.median(rel_spread):.3f}",
                f"{np.percentile(rel_spread, 90):.3f}",
                f"{rel_spread.max():.3f}",
            ]
        )
    reporter(
        "下表按「标签阳性总数」分组统计「折间阳性数极差 / 期望阳性数」。该比值越接近 0, "
        "说明该机制的阳性样本在 5 折间分布越均匀。"
    )
    reporter()
    reporter.table(["标签子集", "标签数", "中位数", "p90", "最大"], spread_rows)
    reporter()

    sel = totals >= 20
    if sel.any():
        idx = np.flatnonzero(sel)
        rel = (per_fold_pos.max(axis=0) - per_fold_pos.min(axis=0)) / (totals / N_SPLITS)
        worst = idx[np.argsort(-rel[idx])][:5]
        worst_rows = []
        for j in worst:
            worst_rows.append(
                [f"`{scored_cols[j]}`", f"{int(totals[j])}"]
                + [f"{int(per_fold_pos[f, j])}" for f in ROUNDS]
                + [f"{rel[j]:.2f}"]
            )
        reporter("折间最不均衡的 5 个机制 (总阳性 ≥ 20):")
        reporter()
        reporter.table(["机制", "总阳性"] + [f"折{f}" for f in ROUNDS] + ["极差/期望"], worst_rows)
        reporter()

    # 解释: 最大药物组对个别机制的垄断
    biggest = fold_a["drug_id"].value_counts().index[0]
    mask_big = (fold_a["drug_id"] == biggest).to_numpy()
    big_pos = y[mask_big].sum(axis=0)
    parts = []
    for j in np.argsort(-big_pos)[:3]:
        if big_pos[j] == 0:
            continue
        parts.append(
            f"`{scored_cols[j]}` {int(big_pos[j]):,}/{int(totals[j]):,} ({big_pos[j] / totals[j]:.1%})"
        )
    if parts:
        reporter(
            f"其中最大药物组 `{biggest}` ({int(mask_big.sum())} 条样本, 位于折 "
            f"{int(fold_a.loc[mask_big, 'outer_fold'].iloc[0])}) 单独贡献了 "
            + "; ".join(parts)
            + " 的正样本。"
        )
        reporter(
            "这类机制的阳性样本在药物层面高度集中, 任何满足「drug_id 整组不拆分」的划分都无法"
            "在折间均衡它们, 属于分组约束的固有性质, 而非划分算法缺陷。"
        )
        reporter()

    # ---- 6. 文件清单 ----
    reporter("## 6. 输出文件")
    reporter()
    file_rows = []
    for name in (
        "folds_drug_group.csv",
        "folds_random.csv",
        "trt_targets_scored.csv",
        "trt_targets_nonscored.csv",
        "ctl_samples.csv",
    ):
        path = OUTPUT_DIR / name
        df_rows = sum(1 for _ in path.open("rb")) - 1
        file_rows.append([f"`{name}`", f"{df_rows:,}", f"{path.stat().st_size / 1e6:.2f} MB", sha256_of(path)[:16]])
    reporter.table(["文件", "数据行数", "大小", "sha256(前16)"], file_rows)
    reporter()
    reporter(f"脚本总耗时: {elapsed:.1f} 秒。")
    reporter()

    return {
        "all_zero": all_zero,
        "missing_by_round": missing_by_round,
        "overlap_rows": overlap_rows,
        "leak_rows": leak_rows,
    }


# --------------------------------------------------------------------------- #
# 8. 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    t_start = time.time()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    data_dir = resolve_data_dir()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = load_raw(data_dir)
    meta = validate_raw(frames)
    table = align_tables(frames, meta)

    trt_mask = table["cp_type"].eq(TREATMENT).to_numpy()
    ctl_mask = table["cp_type"].eq(CONTROL).to_numpy()
    trt = table.loc[trt_mask].reset_index(drop=True)
    ctl = table.loc[ctl_mask].reset_index(drop=True)
    require(len(trt) + len(ctl) == len(table), "处理组 + 对照组 不等于总样本数")

    scored = frames["scored"]
    nonscored = frames["nonscored"]
    scored_cols: list[str] = meta["scored_cols"]  # type: ignore[assignment]
    nonscored_cols: list[str] = meta["nonscored_cols"]  # type: ignore[assignment]

    # 按 sig_id 取处理组标签, 保证与 folds 表顺序完全一致
    scored_aligned = trt[["sig_id"]].merge(scored, on="sig_id", how="left", validate="one_to_one")
    nonscored_aligned = trt[["sig_id"]].merge(nonscored, on="sig_id", how="left", validate="one_to_one")
    require(not scored_aligned.isna().any().any(), "处理组评分标签对齐后出现缺失")
    require(not nonscored_aligned.isna().any().any(), "处理组非评分标签对齐后出现缺失")
    y = scored_aligned[scored_cols].to_numpy(dtype=np.int8)
    require(
        np.array_equal(scored_aligned["sig_id"].to_numpy(), trt["sig_id"].to_numpy()),
        "处理组标签顺序与样本表不一致",
    )

    print("\n[split] 方案 A: 严格按 drug_id 分组五折")
    fold_a_idx, scheme_a_stats = build_scheme_a(trt, y, print)
    print("\n[split] 方案 B: 按记录随机五折")
    fold_b_idx, scheme_b_method = build_scheme_b(y)
    print(f"  - 划分器: {scheme_b_method}")

    fold_a = make_fold_frame(trt, fold_a_idx)
    fold_b = make_fold_frame(trt, fold_b_idx)
    validate_fold_frame(fold_a, "folds_drug_group.csv")
    validate_fold_frame(fold_b, "folds_random.csv")

    # 写盘
    fold_a.to_csv(OUTPUT_DIR / "folds_drug_group.csv", index=False)
    fold_b.to_csv(OUTPUT_DIR / "folds_random.csv", index=False)
    scored_aligned.to_csv(OUTPUT_DIR / "trt_targets_scored.csv", index=False)
    nonscored_aligned.to_csv(OUTPUT_DIR / "trt_targets_nonscored.csv", index=False)
    ctl_out = ctl[["sig_id", "cp_type", "cp_time", "cp_dose", "drug_id"]].copy()
    ctl_out.to_csv(OUTPUT_DIR / "ctl_samples.csv", index=False)

    # 复核: 标签文件与划分文件的 sig_id 顺序必须 100% 一致
    reread = pd.read_csv(OUTPUT_DIR / "folds_drug_group.csv", usecols=["sig_id"])
    reread_scored = pd.read_csv(OUTPUT_DIR / "trt_targets_scored.csv", usecols=["sig_id"])
    reread_nonscored = pd.read_csv(OUTPUT_DIR / "trt_targets_nonscored.csv", usecols=["sig_id"])
    require(
        np.array_equal(reread["sig_id"].to_numpy(), reread_scored["sig_id"].to_numpy()),
        "trt_targets_scored.csv 与 folds_drug_group.csv 的 sig_id 顺序不一致",
    )
    require(
        np.array_equal(reread["sig_id"].to_numpy(), reread_nonscored["sig_id"].to_numpy()),
        "trt_targets_nonscored.csv 与 folds_drug_group.csv 的 sig_id 顺序不一致",
    )
    require(
        pd.read_csv(OUTPUT_DIR / "trt_targets_scored.csv", nrows=0).shape[1] == len(scored_cols) + 1,
        "trt_targets_scored.csv 列数异常",
    )
    require(
        pd.read_csv(OUTPUT_DIR / "trt_targets_nonscored.csv", nrows=0).shape[1] == len(nonscored_cols) + 1,
        "trt_targets_nonscored.csv 列数异常",
    )
    require(
        not set(pd.read_csv(OUTPUT_DIR / "folds_random.csv", usecols=["sig_id"])["sig_id"])
        - set(reread["sig_id"]),
        "folds_random.csv 与 folds_drug_group.csv 样本集合不一致",
    )
    require(len(reread) == len(trt), "folds_drug_group.csv 行数与处理组样本数不一致")

    print("\n" + "=" * 78)
    reporter = Reporter()
    summary = audit(
        reporter,
        meta=meta,
        trt=trt,
        ctl=ctl,
        y=y,
        fold_a=fold_a,
        fold_b=fold_b,
        scheme_b_method=scheme_b_method,
        scheme_a_stats=scheme_a_stats,
        data_dir=data_dir,
        elapsed=time.time() - t_start,
    )
    report_path = OUTPUT_DIR / "fold_audit_report.md"
    reporter.save(report_path)
    print("=" * 78)
    print(f"\n[done] 审计报告: {report_path}")
    print(f"[done] 全部输出位于: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

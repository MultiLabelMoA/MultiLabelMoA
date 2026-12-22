"""Shared utilities for the MoA overnight pipeline.

Everything that more than one experiment needs lives here: path handling, seeding,
device selection, feature assembly, the training loop, the log-loss metric and the
cross-validation driver.

Anti-leakage contract
---------------------
All preprocessing statistics (``StandardScaler``, ``PCA``) are fitted by
``build_features.py`` on the ``fit`` rows of each round only, and cached per round.
This module only *consumes* those cached transforms, so every experiment that calls
:func:`run_cv` inherits the same guarantee.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_SCORED = 206
N_NONSCORED = 402
N_SPLITS = 5
ROUNDS = tuple(range(N_SPLITS))

PROCESSED = ROOT / "data" / "processed"
RAW_CANDIDATES = (ROOT / "lish-moa", ROOT / "data", ROOT / "raw")

# 特征配置: 每组的构成, 顺序与 build_features.py 写出的缓存一致
CONFIG_SPECS: dict[str, list[str]] = {
    "base": ["g", "c", "cond"],
    "only_g": ["g", "cond"],
    "only_c": ["c", "cond"],
    "base_pca": ["g", "c", "cond", "pca_g", "pca_c"],
    "base_stats": ["g", "c", "cond", "stats"],
    "base_pca_stats": ["g", "c", "cond", "pca_g", "pca_c", "stats"],
}


# --------------------------------------------------------------------------- #
# 路径与日志
# --------------------------------------------------------------------------- #
class Paths:
    """结果目录布局, 由 ``configure`` 按 ``--results-dir`` 重定向。"""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.figures = self.root / "figures"
        self.tables = self.root / "tables"
        self.preds = self.root / "preds"
        self.transformers = self.root / "transformers"
        self.features = self.root / "features"
        self.log_file = self.root / "overnight.log"

    def ensure(self) -> "Paths":
        for p in (self.root, self.figures, self.tables, self.preds, self.transformers, self.features):
            p.mkdir(parents=True, exist_ok=True)
        return self


PATHS = Paths(ROOT / "results")
QUICK = False


def configure(results_dir: str | Path | None = None, quick: bool = False) -> Paths:
    """设置本次运行的输出目录与快速验证模式。

    注意: 这里 **原地修改** ``PATHS`` 而不是重新绑定, 因为各实验模块都通过
    ``from common import PATHS`` 持有同一个对象引用; 重新绑定会让它们指向旧目录。
    """
    global QUICK
    if results_dir is not None:
        target = Paths(Path(results_dir))
        PATHS.root = target.root
        PATHS.figures = target.figures
        PATHS.tables = target.tables
        PATHS.preds = target.preds
        PATHS.transformers = target.transformers
        PATHS.features = target.features
        PATHS.log_file = target.log_file
    PATHS.ensure()
    QUICK = bool(quick)
    return PATHS


def log(message: str) -> None:
    """打印并追加写入 ``results/overnight.log``。"""
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    PATHS.ensure()
    with PATHS.log_file.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def banner(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def setup_matplotlib() -> None:
    """无界面后端 + 中文字体。

    不设置字体时 matplotlib 会把中文渲染成方框 (缺 CJK 字形), 图就无法交付。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        log(f"[device] CUDA 可用: {name} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
    else:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
        log(f"[device] 未检测到 CUDA, 使用 CPU ({os.cpu_count()} 线程)")
    return device


# --------------------------------------------------------------------------- #
# 数据读取
# --------------------------------------------------------------------------- #
def resolve_raw_dir() -> Path:
    env = os.environ.get("MOA_DATA_DIR")
    candidates = [Path(env)] if env else []
    candidates.extend(RAW_CANDIDATES)
    for cand in candidates:
        if (cand / "test_features.csv").is_file() and (cand / "train_features.csv").is_file():
            return cand
    raise FileNotFoundError(f"找不到原始数据目录, 已尝试: {[str(c) for c in candidates]}")


def load_folds(which: str = "drug_group") -> pd.DataFrame:
    path = PROCESSED / f"folds_{which}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"缺少划分文件 {path}, 请先运行 src/make_folds.py")
    return pd.read_csv(path)


def load_targets() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """返回 (评分标签 206, 非评分标签 402, sig_id 顺序)。"""
    scored = pd.read_csv(PROCESSED / "trt_targets_scored.csv")
    nonscored = pd.read_csv(PROCESSED / "trt_targets_nonscored.csv")
    if not np.array_equal(scored["sig_id"].to_numpy(), nonscored["sig_id"].to_numpy()):
        raise ValueError("评分与非评分标签文件的 sig_id 顺序不一致")
    sc_cols = [c for c in scored.columns if c != "sig_id"]
    ns_cols = [c for c in nonscored.columns if c != "sig_id"]
    return (
        scored[sc_cols].to_numpy(np.float32),
        nonscored[ns_cols].to_numpy(np.float32),
        scored["sig_id"].tolist(),
    )


def load_round_components(round_id: int, split: str) -> dict[str, np.ndarray]:
    """读取某轮某数据集 (trt/test) 的已变换特征分量。"""
    path = PATHS.features / f"round_{round_id}_{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"缺少特征缓存 {path}, 请先运行 src/build_features.py")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def assemble(comps: dict[str, np.ndarray], config: str) -> np.ndarray:
    """按配置拼接特征列。"""
    parts = [comps[key] for key in CONFIG_SPECS[config]]
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def load_config_manifest() -> dict:
    path = PATHS.root / "feature_configs.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}, 请先运行 src/build_features.py")
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def logloss_from_logits(logits: torch.Tensor, target: torch.Tensor, n_cols: int | None = None) -> float:
    """列平均 Log Loss (与 Kaggle MoA 官方口径一致: 先按标签平均, 再对标签取平均)。"""
    if n_cols is not None:
        logits = logits[:, :n_cols]
        target = target[:, :n_cols]
    loss = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return float(loss.mean(dim=0).mean().item())


def columnwise_logloss(y_true: np.ndarray, prob: np.ndarray, eps: float = 1e-15) -> float:
    """numpy 版本的列平均 Log Loss。"""
    p = np.clip(prob.astype(np.float64), eps, 1.0 - eps)
    y = y_true.astype(np.float64)
    ll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(ll.mean(axis=0).mean())


# --------------------------------------------------------------------------- #
# 训练配置与训练循环
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10
    scheduler: str = "plateau"  # plateau | cosine
    dropout: float = 0.3
    hidden: int = 1024
    n_layers: int = 3
    label_smoothing: float = 0.0
    # proj_1dcnn 的投影规模: channels * length 相当于表格模型的 hidden_dim
    proj_channels: int = 64
    proj_length: int = 16

    def to_row(self) -> dict:
        return asdict(self)


def _as_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array, dtype=np.float32), device=device)


@torch.no_grad()
def predict_logits(model: nn.Module, X: torch.Tensor, batch_size: int = 8192) -> torch.Tensor:
    model.eval()
    chunks = []
    for start in range(0, X.shape[0], batch_size):
        chunks.append(model(X[start : start + batch_size]))
    return torch.cat(chunks, dim=0)


def train_model(
    model: nn.Module,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    cfg: TrainConfig,
    device: torch.device,
    n_eval_cols: int | None = None,
    seed: int = SEED,
    loss_fn=None,
    optimizer=None,
) -> tuple[nn.Module, dict[str, list[float]], float, int]:
    """训练单个模型: AdamW（或传入的优化器）+ 调度器 + 基于 eval Log Loss 的早停与最佳权重恢复。

    ``loss_fn`` 可选，默认使用 ``nn.BCEWithLogitsLoss()``；传入自定义
    训练损失时，早停/评估仍然使用未加权的 206 列 Log Loss（官方口径）。
    ``optimizer`` 可选，默认使用 AdamW；传入已构造好的优化器（如 MuonAdamW）
    时直接使用它，调度器仍按 ``cfg.scheduler`` 工作。
    返回 (最佳权重模型, 曲线, 最佳 eval 损失, 实际训练 epoch 数)。
    """
    set_seed(seed)
    model = model.to(device)
    Xf = _as_tensor(X_fit, device)
    yf = _as_tensor(y_fit, device)
    Xe = _as_tensor(X_eval, device)
    ye = _as_tensor(y_eval, device)

    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.scheduler == "cosine":
        scheduler: object = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
        )
    criterion = loss_fn if loss_fn is not None else nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history: dict[str, list[float]] = {"train": [], "internal": []}
    bad_epochs = 0
    epochs_run = 0

    n_train = Xf.shape[0]
    drop_last = n_train > cfg.batch_size
    for epoch in range(cfg.epochs):
        epochs_run = epoch + 1
        model.train()
        perm = torch.randperm(n_train, device=device)
        running, seen = 0.0, 0
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            if drop_last and idx.numel() < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(Xf[idx])
            loss = criterion(logits, yf[idx])
            loss.backward()
            clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.item()) * idx.numel()
            seen += int(idx.numel())
        train_loss = running / max(seen, 1)

        eval_logits = predict_logits(model, Xe)
        eval_loss = logloss_from_logits(eval_logits, ye, n_eval_cols)
        history["train"].append(train_loss)
        history["internal"].append(eval_loss)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(eval_loss)
        else:
            scheduler.step()

        if eval_loss < best_loss - 1e-6:
            best_loss = eval_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    del Xf, yf, Xe, ye
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, history, best_loss, epochs_run


# --------------------------------------------------------------------------- #
# 交叉验证驱动
# --------------------------------------------------------------------------- #
def make_model(model_name: str, n_features: int, cfg: TrainConfig, n_out: int = N_SCORED):
    """延迟导入, 避免 common <-> models 的循环依赖。"""
    from models import build_model

    return build_model(model_name, n_features, n_out, cfg)


def run_cv(
    model_name: str,
    cfg: TrainConfig,
    feature_config: str,
    folds: pd.DataFrame,
    y_scored: np.ndarray,
    y_aux: np.ndarray | None = None,
    task: str = "scored",
    device: torch.device | None = None,
    rounds: tuple[int, ...] = ROUNDS,
    collect_test: bool = True,
    tag: str = "",
    seed: int = SEED,
) -> dict[str, object]:
    """在给定划分上跑完整五折, 返回 OOF / 每折损失 / 测试预测 / 训练曲线。

    ``task='multitask'`` 时同时预测 206 评分 + 402 非评分标签 (联合 BCE),
    但早停与打分只取前 206 列。
    """
    device = device or get_device()
    n_trt = len(folds)
    y_all = y_scored if task == "scored" else np.concatenate([y_scored, y_aux], axis=1)

    oof = np.zeros((n_trt, N_SCORED), dtype=np.float32)
    oof_mask = np.zeros(n_trt, dtype=bool)
    fold_losses: list[float] = []
    internal_losses: list[float] = []
    histories: list[dict[str, list[float]]] = []
    epochs_run: list[int] = []
    test_preds: list[np.ndarray] = []
    fold_seconds: list[float] = []
    n_params = 0
    test_is_trt: np.ndarray | None = None

    for k in rounds:
        t0 = time.time()
        role = folds[f"round_{k}"].to_numpy()
        tr_comps = load_round_components(k, "trt")
        fit_mask = role == "fit"
        int_mask = role == "internal_val"
        out_mask = role == "outer_val"

        X_all = assemble(tr_comps, feature_config)
        y_fit = y_all[fit_mask]
        y_int = y_all[int_mask]
        y_out = y_all[out_mask]

        # 必须在建模型之前固定种子, 否则初始权重取决于此前消耗的随机数, 结果不可复现
        set_seed(seed)
        model = make_model(model_name, X_all.shape[1], cfg, n_out=y_all.shape[1])
        n_params = sum(p.numel() for p in model.parameters())

        model, hist, best_int, n_ep = train_model(
            model,
            X_all[fit_mask],
            y_fit,
            X_all[int_mask],
            y_int,
            cfg,
            device,
            n_eval_cols=N_SCORED,
        )
        out_logits = predict_logits(model, _as_tensor(X_all[out_mask], device))
        oof[out_mask] = torch.sigmoid(out_logits)[:, :N_SCORED].cpu().numpy()
        oof_mask[out_mask] = True
        fold_out_loss = logloss_from_logits(out_logits, _as_tensor(y_out, device), N_SCORED)
        fold_losses.append(fold_out_loss)
        internal_losses.append(best_int)
        histories.append(hist)
        epochs_run.append(n_ep)

        if collect_test:
            test_comps = load_round_components(k, "test")
            X_test = assemble(test_comps, feature_config)
            test_is_trt = test_comps["is_trt"].astype(bool)
            test_logits = predict_logits(model, _as_tensor(X_test, device))
            test_prob = torch.sigmoid(test_logits)[:, :N_SCORED].cpu().numpy().astype(np.float32)
            test_prob[~test_is_trt] = 0.0  # 测试集对照 (ctl_vehicle) 预测置 0
            test_preds.append(test_prob)
            del X_test, test_logits, test_prob

        del X_all, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        fold_seconds.append(time.time() - t0)
        log(
            f"    [round_{k}] internal={best_int:.6f} outer={fold_out_loss:.6f} "
            f"epochs={n_ep} time={fold_seconds[-1]:.1f}s"
        )

    if not oof_mask.all():
        missing = int((~oof_mask).sum())
        log(f"    [warn] {tag or model_name}: {missing} 个样本未被任何 outer_val 覆盖")

    return {
        "oof": oof,
        "fold_losses": fold_losses,
        "internal_losses": internal_losses,
        "histories": histories,
        "epochs_run": epochs_run,
        "test_preds": test_preds,
        "fold_seconds": fold_seconds,
        "n_params": n_params,
        "n_test_trt": int(test_is_trt.sum()) if test_is_trt is not None else 0,
    }


def oof_logloss(oof: np.ndarray, y_scored: np.ndarray) -> float:
    return columnwise_logloss(y_scored, oof)


def save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)

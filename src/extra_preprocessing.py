"""Fold-specific preprocessing for the two extra CNN models.

Every transform in this module is fitted on the ``fit`` rows of one round only.
The resulting orders / coordinates / pixel maps are saved so the exact
preprocessing can be reproduced and inspected.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import squareform
from sklearn.decomposition import KernelPCA, PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import common

N_G = 772
N_C = 100
N_COND = 4


def encode_conditions(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """cp_time one-hot (24/48/72) + cp_dose D2=1, matching build_features.py."""
    time_values = frame["cp_time"].to_numpy()
    cols = [np.isclose(time_values, t).astype(np.float32) for t in (24, 48, 72)]
    dose = (frame["cp_dose"].astype(str) == "D2").to_numpy(np.float32)
    matrix = np.column_stack([*cols, dose]).astype(np.float32)
    names = ["cond_time_24", "cond_time_48", "cond_time_72", "cond_dose_D2"]
    return matrix, names


def load_extra_data(folds_file: str | Path | None = None) -> dict:
    """Load raw features, labels, folds, test features and submission order.

    ``folds_file=None`` keeps the original ``folds_drug_group.csv`` behavior.
    For the D+ / E sweep, pass ``MoA_CV_v1_seed42(1)/folds_Dplus.csv`` or
    ``.../folds_E.csv``.
    """
    raw = common.resolve_raw_dir()
    if folds_file is None:
        folds = common.load_folds("drug_group")
    else:
        folds_path = Path(folds_file)
        if not folds_path.is_absolute():
            folds_path = common.ROOT / folds_path
        folds = pd.read_csv(folds_path)
        required = {"sig_id", "drug_id", "outer_fold", "round_0", "round_1", "round_2", "round_3", "round_4"}
        missing_cols = required - set(folds.columns)
        if missing_cols:
            raise ValueError(f"{folds_path} is missing columns: {sorted(missing_cols)}")
    y, y_aux, sig_ids = common.load_targets()
    if not np.array_equal(folds["sig_id"].to_numpy(), np.asarray(sig_ids)):
        raise ValueError("folds_drug_group.csv and trt_targets_scored.csv sig_id order differ")

    scored = pd.read_csv(common.PROCESSED / "trt_targets_scored.csv")
    label_names = [c for c in scored.columns if c != "sig_id"]

    tr = pd.read_csv(raw / "train_features.csv").set_index("sig_id")
    if not set(folds["sig_id"]).issubset(set(tr.index)):
        raise ValueError("some fold sig_id values are missing from train_features.csv")
    tr = tr.loc[folds["sig_id"]].reset_index()
    if not (tr["cp_type"].to_numpy() == "trt_cp").all():
        raise ValueError("training folds contain non-trt_cp rows")

    g_cols = [c for c in tr.columns if c.startswith("g-")]
    c_cols = [c for c in tr.columns if c.startswith("c-")]
    if len(g_cols) != N_G or len(c_cols) != N_C:
        raise ValueError(f"unexpected feature counts: g={len(g_cols)}, c={len(c_cols)}")

    cond_train, cond_names = encode_conditions(tr)

    te = pd.read_csv(raw / "test_features.csv").set_index("sig_id")
    submission = pd.read_csv(raw / "sample_submission.csv")
    if not submission["sig_id"].is_unique:
        raise ValueError("sample_submission.csv has duplicate sig_id")
    missing = set(submission["sig_id"]) - set(te.index)
    if missing:
        raise ValueError(f"{len(missing)} submission sig_id values are missing from test_features.csv")
    te = te.loc[submission["sig_id"]].reset_index()
    cond_test, _ = encode_conditions(te)
    test_is_trt = (te["cp_type"].to_numpy() == "trt_cp")
    if int(test_is_trt.sum()) != 3624:
        raise ValueError(f"expected 3624 test trt_cp rows, got {int(test_is_trt.sum())}")

    return {
        "folds": folds,
        "y": y.astype(np.float32),
        "y_aux": y_aux.astype(np.float32),
        "label_names": label_names,
        "g_train": tr[g_cols].to_numpy(np.float32),
        "c_train": tr[c_cols].to_numpy(np.float32),
        "cond_train": cond_train,
        "g_test": te[g_cols].to_numpy(np.float32),
        "c_test": te[c_cols].to_numpy(np.float32),
        "cond_test": cond_test,
        "test_is_trt": test_is_trt,
        "test_sig_id": submission["sig_id"].to_numpy(),
        "train_sig_id": folds["sig_id"].to_numpy(),
        "g_cols": g_cols,
        "c_cols": c_cols,
        "cond_names": cond_names,
    }


def standardize_fold(
    g: np.ndarray,
    c: np.ndarray,
    g_test: np.ndarray,
    c_test: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit g/c StandardScaler on fit rows only, then transform all rows + test."""
    scaler_g = StandardScaler().fit(g[fit_mask])
    scaler_c = StandardScaler().fit(c[fit_mask])
    out = (
        scaler_g.transform(g).astype(np.float32),
        scaler_c.transform(c).astype(np.float32),
        scaler_g.transform(g_test).astype(np.float32),
        scaler_c.transform(c_test).astype(np.float32),
    )
    for arr in out:
        if not np.isfinite(arr).all():
            raise ValueError("non-finite values after standardization")
    return out


def correlation_cluster_order(X_fit_std: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return correlation matrix, distance matrix and hierarchical leaf order.

    dist = clip(1 - |corr|, 0, 2), average linkage on the condensed matrix.
    """
    X = np.asarray(X_fit_std, dtype=np.float64)
    n = X.shape[1]
    valid = X.std(axis=0) > 1e-12
    corr = np.eye(n, dtype=np.float64)
    if int(valid.sum()) > 1:
        corr[np.ix_(valid, valid)] = np.corrcoef(X[:, valid], rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)

    dist = np.clip(1.0 - np.abs(corr), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0
    Z = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(Z).astype(np.int64)
    return corr.astype(np.float32), dist.astype(np.float32), order


def _rotate_to_min_area_rect(coords: np.ndarray) -> np.ndarray:
    """Rotate 2D points to the minimum-area bounding rectangle orientation."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.shape[0] == 0:
        return pts
    try:
        hull = ConvexHull(pts)
        hull_pts = pts[hull.vertices]
    except Exception:  # degenerate / collinear points
        hull_pts = pts
    best_angle = 0.0
    if len(hull_pts) >= 3:
        best_area = float("inf")
        for i in range(len(hull_pts)):
            p1 = hull_pts[i]
            p2 = hull_pts[(i + 1) % len(hull_pts)]
            dx, dy = p2 - p1
            angle = math.atan2(dy, dx)
            c, s = math.cos(-angle), math.sin(-angle)
            R = np.array([[c, -s], [s, c]])
            rot = pts @ R.T
            area = float(
                (rot[:, 0].max() - rot[:, 0].min()) * (rot[:, 1].max() - rot[:, 1].min())
            )
            if area < best_area:
                best_area = area
                best_angle = angle
    c, s = math.cos(-best_angle), math.sin(-best_angle)
    R = np.array([[c, -s], [s, c]])
    return pts @ R.T


def map_coords_to_grid(rotated: np.ndarray, img_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly scale rotated coordinates to a discrete (H, W) grid."""
    H = W = int(img_size)
    pts = np.asarray(rotated, dtype=np.float64)
    xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
    ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
    if xmax - xmin < 1e-12:
        xnorm = np.full(len(pts), 0.5)
    else:
        xnorm = (pts[:, 0] - xmin) / (xmax - xmin)
    if ymax - ymin < 1e-12:
        ynorm = np.full(len(pts), 0.5)
    else:
        ynorm = (pts[:, 1] - ymin) / (ymax - ymin)
    cols = np.clip(np.rint(xnorm * (W - 1)).astype(np.int64), 0, W - 1)
    rows = np.clip(np.rint(ynorm * (H - 1)).astype(np.int64), 0, H - 1)
    pixel_idx = rows * W + cols
    return rows, cols, pixel_idx


def deepinsight_mapping(
    g_fit_std: np.ndarray,
    c_fit_std: np.ndarray,
    pca_components: int = 50,
    embed_method: str = "tsne",
    tsne_metric: str = "cosine",
    perplexity: float = 30.0,
    img_size: int = 32,
    seed: int = 42,
) -> dict:
    """Fit DeepInsight feature-to-2D mapping on fit rows only."""
    X_fit = np.hstack([g_fit_std, c_fit_std]).astype(np.float64)
    n_features = X_fit.shape[1]
    if n_features != N_G + N_C:
        raise ValueError(f"expected {N_G + N_C} features, got {n_features}")

    # Features are rows; experiments are the sample dimension.
    X_by_samples = X_fit.T
    n_comp = int(min(pca_components, n_features - 1, X_by_samples.shape[1] - 1))
    n_comp = max(2, n_comp)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    Z = pca.fit_transform(X_by_samples)  # (872, n_comp)

    if embed_method == "tsne":
        perp = float(min(perplexity, len(Z) - 1))
        embedder = TSNE(
            n_components=2,
            metric=tsne_metric,
            perplexity=perp,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        )
        coords = embedder.fit_transform(Z)
    elif embed_method == "kpca":
        embedder = KernelPCA(n_components=2, kernel="cosine", random_state=seed)
        coords = embedder.fit_transform(Z)
    else:
        raise ValueError(f"unknown embed_method: {embed_method}")

    coords = np.nan_to_num(np.asarray(coords, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    rotated = _rotate_to_min_area_rect(coords)
    rows, cols, pixel_idx = map_coords_to_grid(rotated, img_size)
    H = W = int(img_size)
    n_pixels = H * W

    feature_names = [f"g-{i}" for i in range(N_G)] + [f"c-{i}" for i in range(N_C)]
    feature_types = ["g"] * N_G + ["c"] * N_C
    pixel_table = pd.DataFrame(
        {
            "feature_index": np.arange(n_features),
            "feature_name": feature_names,
            "feature_type": feature_types,
            "x": coords[:, 0],
            "y": coords[:, 1],
            "rot_x": rotated[:, 0],
            "rot_y": rotated[:, 1],
            "row": rows,
            "col": cols,
            "pixel_index": pixel_idx,
        }
    )

    counts = np.bincount(pixel_idx, minlength=n_pixels).astype(np.float64)
    agg = np.zeros((n_pixels, n_features), dtype=np.float32)
    agg[pixel_idx, np.arange(n_features)] = (1.0 / counts[pixel_idx]).astype(np.float32)

    return {
        "coords": coords.astype(np.float32),
        "rotated": rotated.astype(np.float32),
        "rows": rows,
        "cols": cols,
        "pixel_idx": pixel_idx,
        "pixel_table": pixel_table,
        "agg": agg,
        "feature_names": feature_names,
        "feature_types": feature_types,
        "img_size": H,
        "pca_components": n_comp,
        "pca_explained_variance": float(np.sum(pca.explained_variance_ratio_)),
        "embed_method": embed_method,
        "tsne_metric": tsne_metric,
        "n_pixels_used": int((counts > 0).sum()),
        "n_collision_pixels": int(((counts > 1)).sum()),
        "n_features": n_features,
    }


# --------------------------------------------------------------------------- #
# Save helpers
# --------------------------------------------------------------------------- #
def save_cluster_orders(out_dir: Path, round_id: int, g_order: np.ndarray, c_order: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"g_order_fold{round_id}.npy", g_order)
    np.save(out_dir / f"c_order_fold{round_id}.npy", c_order)
    payload = {
        "round": int(round_id),
        "g_order": [int(v) for v in g_order],
        "c_order": [int(v) for v in c_order],
    }
    (out_dir / f"cluster_orders_fold{round_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_cluster_heatmap(
    out_dir: Path,
    round_id: int,
    g_corr: np.ndarray,
    g_order: np.ndarray,
    c_corr: np.ndarray,
    c_order: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))
    panels = [
        (axes[0, 0], g_corr, "g- 原始顺序", "g- 相关矩阵（原始列序）"),
        (axes[0, 1], g_corr[np.ix_(g_order, g_order)], "g- 聚类重排后", "g- 相关矩阵（层次聚类重排）"),
        (axes[1, 0], c_corr, "c- 原始顺序", "c- 相关矩阵（原始列序）"),
        (axes[1, 1], c_corr[np.ix_(c_order, c_order)], "c- 聚类重排后", "c- 相关矩阵（层次聚类重排）"),
    ]
    for ax, mat, title, _ in panels:
        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("特征（重排后）")
        ax.set_ylabel("特征（重排后）")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    fig.suptitle(f"相关性层次聚类重排：fold {round_id}（仅用 fit 集拟合）", fontsize=13)
    fig.savefig(out_dir / f"cluster_corr_heatmap_round{round_id}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def save_deepinsight_artifacts(out_dir: Path, round_id: int, mapping: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"coords_fold{round_id}.npy", mapping["coords"])
    np.save(out_dir / f"pixel_agg_fold{round_id}.npy", mapping["agg"])
    mapping["pixel_table"].to_csv(out_dir / f"pixel_table_fold{round_id}.csv", index=False)
    meta = {
        "round": int(round_id),
        "img_size": int(mapping["img_size"]),
        "pca_components": int(mapping["pca_components"]),
        "pca_explained_variance": float(mapping["pca_explained_variance"]),
        "embed_method": mapping["embed_method"],
        "tsne_metric": mapping["tsne_metric"],
        "n_pixels_used": int(mapping["n_pixels_used"]),
        "n_collision_pixels": int(mapping["n_collision_pixels"]),
        "n_features": int(mapping["n_features"]),
        "feature_names": mapping["feature_names"],
        "feature_types": mapping["feature_types"],
    }
    (out_dir / f"mapping_meta_fold{round_id}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save_deepinsight_examples(
    out_dir: Path,
    mapping: dict,
    sample_features_std: np.ndarray,
    sample_sig_id: str,
    round_id: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    coords = mapping["coords"]
    types = np.asarray(mapping["feature_types"])
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    for t, color, label in (("g", "#2b6cb0", "g- 基因表达（772）"), ("c", "#c05621", "c- 细胞活力（100）")):
        mask = types == t
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.75, c=color, label=label, edgecolors="none")
    ax.set_title(
        f"DeepInsight 特征 2D 分布（round_{round_id}，{mapping['embed_method']}，"
        f"PCA {mapping['pca_components']} 维）"
    )
    ax.set_xlabel("t-SNE / 降维维度 1")
    ax.set_ylabel("t-SNE / 降维维度 2")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"feature_map_example_round{round_id}.png", dpi=150)
    plt.close(fig)

    H = int(mapping["img_size"])
    img = np.asarray(sample_features_std, dtype=np.float32) @ mapping["agg"].T
    img = img.reshape(H, H)
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    im = ax.imshow(img, cmap="RdBu_r", aspect="equal")
    ax.set_title(f"示例样本成像（round_{round_id}，outer_val）\n{sample_sig_id}", fontsize=10)
    ax.set_xlabel("像素列")
    ax.set_ylabel("像素行")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / f"sample_image_example_round{round_id}.png", dpi=150)
    plt.close(fig)

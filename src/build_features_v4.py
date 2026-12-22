#!/usr/bin/env python3
"""Fit-only feature cache builder for the 4+1 protocol (v4).

For each split (``drug_group`` or ``E``) and outer fold ``k`` in 0..4::

    fit_mask = folds["outer_fold"].to_numpy() != k   # 4 folds (~80%)
    held-out = folds["outer_fold"].to_numpy() == k   # val + test (1 fold)

Every transform is fitted on ``fit_mask`` rows only.  No target labels are used,
and the held-out fold / test set are only ever passed through ``transform``.

Components computed once per fold
---------------------------------
g_std, c_std   StandardScaler fit on fit rows of raw g / c
g_raw, c_raw   raw float32 values (no transform)
g_rg,  c_rg    QuantileTransformer(n_quantiles=1000, output_distribution="normal",
               subsample=100000, random_state=42) fit on fit rows
stats          row mean/std/min/max/skew/kurtosis of raw g and c (12 cols),
               StandardScaler fit on fit rows
stats_extra    row q10/q25/q50/q75/q90/iqr/frac_zero/frac_pos/l2/mad of raw
               g and c (20 cols), StandardScaler fit on fit rows
pca_{g,c}_{std,raw,rg}
               PCA(svd_solver="full", random_state=42) fit on fit rows of each
               representation; the full score matrix is standardized with a
               StandardScaler fit on fit rows (full 772 g / 100 c components
               are kept so any prefix can be sliced)
pca_{g,c}_raw_nostd
               unstandardized PCA scores of the raw representation (only used
               by the ``raw_pca_nostd`` spec)
cond           condition one-hot (cp_time 24/48/72 + cp_dose D2) (4 cols)

Outputs
-------
results/v4/features_{split}/{spec}/round_{k}.npz
    X (21948, d) float32, X_test (3982, d) float32,
    sig_id (train, folds order), test_sig_id (submission order), is_trt (test)
results/v4/features_{split}/{spec}/manifest.json
results/v4/features_{split}/manifest.json
results/v4/features_{split}/transformers/fold_{k}.pkl
results/v4/features_{split}/_build.log
results/v4/features_{split}/_verify.json      (with --verify / --verify-only)

The build is resumable: existing ``round_{k}.npz`` files are skipped unless
``--force`` is given.  Writes are atomic (temp file + replace).

Usage
-----
    python src/build_features_v4.py --splits drug_group,E --specs all \
        --out-dir results/v4
    python src/build_features_v4.py --splits E --specs std_pca_stats --force
    python src/build_features_v4.py --verify-only --specs all
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import extra_preprocessing as ep  # noqa: E402
from build_features import row_statistics  # noqa: E402  (exact parity with features_E)

# --------------------------------------------------------------------------- #
# Constants / spec table
# --------------------------------------------------------------------------- #
SEED = 42
N_FOLDS = 5
N_TRT = 21948
N_TEST = 3982
N_TEST_TRT = 3624
N_G = 772
N_C = 100
N_COND = 4
PROTOCOL = "4+1: fit = outer_fold != k (4 folds), val+test = outer_fold == k"

SPLIT_FOLDS: dict[str, Path] = {
    "drug_group": ROOT / "data" / "processed" / "folds_drug_group.csv",
    "E": ROOT / "MoA_CV_v1_seed42(1)" / "folds_E.csv",
}

STAT_NAMES = ("mean", "std", "min", "max", "skew", "kurtosis")
EXTRA_STAT_NAMES = ("q10", "q25", "q50", "q75", "q90", "iqr", "frac_zero", "frac_pos", "l2", "mad")
STATS_NAMES = [f"stats_{grp}_{name}" for grp in ("g", "c") for name in STAT_NAMES]
STATS_EXTRA_NAMES = [f"stats_extra_{grp}_{name}" for grp in ("g", "c") for name in EXTRA_STAT_NAMES]

# Exact part order for every spec.  Generic specs first, then the CNN layout
# (g and c first, cond last, for clustered_branch_1dcnn / deepinsight_2dcnn).
SPECS: dict[str, list[str]] = {
    "std_pca_stats": ["g_std", "c_std", "cond", "pca_g_std50", "pca_c_std15", "stats"],
    "raw_pca": ["pca_g_raw50", "pca_c_raw15", "cond"],
    "raw_pca_nostd": ["pca_g_raw_nostd50", "pca_c_raw_nostd15", "cond"],
    "raw_pca_stats": ["pca_g_raw50", "pca_c_raw15", "stats", "cond"],
    "std_pca": ["pca_g_std50", "pca_c_std15", "cond"],
    "rg_pca": ["pca_g_rg50", "pca_c_rg15", "cond"],
    "rg_pca_stats": ["pca_g_rg50", "pca_c_rg15", "stats", "cond"],
    "raw": ["g_raw", "c_raw", "cond"],
    "std": ["g_std", "c_std", "cond"],
    "rg": ["g_rg", "c_rg", "cond"],
    "raw_pca256_stats": ["pca_g_raw200", "pca_c_raw40", "stats", "cond"],
    "std_pca256_stats": ["pca_g_std200", "pca_c_std40", "stats", "cond"],
    "raw_pca_stats_extra": ["pca_g_raw50", "pca_c_raw15", "stats", "stats_extra", "cond"],
    "raw_stats": ["g_raw", "c_raw", "stats", "cond"],
    "raw_stats_extra": ["g_raw", "c_raw", "stats", "stats_extra", "cond"],
    "std_pca_stats_extra": ["g_std", "c_std", "cond", "pca_g_std50", "pca_c_std15", "stats", "stats_extra"],
    "raw_pca_g100_c20": ["pca_g_raw100", "pca_c_raw20", "cond"],
    "raw_pca_g30_c10": ["pca_g_raw30", "pca_c_raw10", "cond"],
    "cnn_raw": ["g_raw", "c_raw", "cond"],
    "cnn_std": ["g_std", "c_std", "cond"],
    "cnn_rg": ["g_rg", "c_rg", "cond"],
    "cnn_953": ["g_std", "c_std", "pca_g_std50", "pca_c_std15", "stats", "cond"],
    "cnn_raw_pca_stats": ["g_raw", "c_raw", "pca_g_raw50", "pca_c_raw15", "stats", "cond"],
    "cnn_rg_pca_stats": ["g_rg", "c_rg", "pca_g_rg50", "pca_c_rg15", "stats", "cond"],
    "cnn_raw_stats": ["g_raw", "c_raw", "stats", "cond"],
    "cnn_raw_stats_extra": ["g_raw", "c_raw", "stats", "stats_extra", "cond"],
    "cnn_std_pca_stats_extra": ["g_std", "c_std", "pca_g_std50", "pca_c_std15", "stats", "stats_extra", "cond"],
}

EXPECTED_DIMS: dict[str, int] = {
    "std_pca_stats": 953,
    "raw_pca": 69,
    "raw_pca_nostd": 69,
    "raw_pca_stats": 81,
    "std_pca": 69,
    "rg_pca": 69,
    "rg_pca_stats": 81,
    "raw": 876,
    "std": 876,
    "rg": 876,
    "raw_pca256_stats": 256,
    "std_pca256_stats": 256,
    "raw_pca_stats_extra": 101,
    "raw_stats": 888,
    "raw_stats_extra": 908,
    "std_pca_stats_extra": 973,
    "raw_pca_g100_c20": 124,
    "raw_pca_g30_c10": 44,
    "cnn_raw": 876,
    "cnn_std": 876,
    "cnn_rg": 876,
    "cnn_953": 953,
    "cnn_raw_pca_stats": 953,
    "cnn_rg_pca_stats": 953,
    "cnn_raw_stats": 888,
    "cnn_raw_stats_extra": 908,
    "cnn_std_pca_stats_extra": 973,
}

_PCA_PART_RE = re.compile(r"pca_([gc])_(std|raw_nostd|raw|rg)(\d+)")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
class SplitLogger:
    """Print to stdout and append the same lines to ``_build.log``."""

    def __init__(self, log_path: Path, prefix: str = "") -> None:
        self.log_path = Path(log_path)
        self.prefix = prefix
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.log_path.open("a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {self.prefix}{message}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _relpath(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _parse_splits(raw: str) -> list[str]:
    names = [s.strip() for s in raw.split(",") if s.strip()]
    if not names:
        raise SystemExit("--splits is empty")
    unknown = [s for s in names if s not in SPLIT_FOLDS]
    if unknown:
        raise SystemExit(f"unknown split(s) {unknown}; available: {list(SPLIT_FOLDS)}")
    return names


def _parse_specs(raw: str) -> list[str]:
    text = raw.strip()
    if text.lower() == "all":
        return list(SPECS)
    names = [s.strip() for s in text.split(",") if s.strip()]
    if not names:
        raise SystemExit("--specs is empty")
    unknown = [s for s in names if s not in SPECS]
    if unknown:
        raise SystemExit(f"unknown spec(s) {unknown}; available: {list(SPECS)}")
    selected = set(names)
    return [s for s in SPECS if s in selected]  # deterministic SPECS order


def _resolve_split_folds(split: str) -> Path:
    path = SPLIT_FOLDS[split]
    if not path.is_file():
        raise SystemExit(f"folds file not found: {path}")
    return path


def _make_names(data: dict[str, Any]) -> dict[str, list[str]]:
    return {
        "g": list(data["g_cols"]),
        "c": list(data["c_cols"]),
        "cond": list(data["cond_names"]),
        "stats": list(STATS_NAMES),
        "stats_extra": list(STATS_EXTRA_NAMES),
    }


# --------------------------------------------------------------------------- #
# Spec / part introspection
# --------------------------------------------------------------------------- #
def part_dim(part: str) -> int:
    if part in ("g_std", "g_raw", "g_rg"):
        return N_G
    if part in ("c_std", "c_raw", "c_rg"):
        return N_C
    if part == "cond":
        return N_COND
    if part == "stats":
        return len(STATS_NAMES)
    if part == "stats_extra":
        return len(STATS_EXTRA_NAMES)
    match = _PCA_PART_RE.fullmatch(part)
    if match is None:
        raise ValueError(f"unknown feature part: {part!r}")
    return int(match.group(3))


def spec_dim(spec: str) -> int:
    return sum(part_dim(part) for part in SPECS[spec])


def part_columns(part: str, names: dict[str, list[str]]) -> list[str]:
    if part in ("g_std", "g_raw", "g_rg"):
        return list(names["g"])
    if part in ("c_std", "c_raw", "c_rg"):
        return list(names["c"])
    if part in ("cond", "stats", "stats_extra"):
        return list(names[part])
    match = _PCA_PART_RE.fullmatch(part)
    if match is None:
        raise ValueError(f"unknown feature part: {part!r}")
    group, rep, n_comp = match.group(1), match.group(2), int(match.group(3))
    return [f"pca_{group}_{rep}_{i}" for i in range(n_comp)]


def spec_columns(spec: str, names: dict[str, list[str]]) -> list[str]:
    columns: list[str] = []
    for part in SPECS[spec]:
        columns.extend(part_columns(part, names))
    return columns


def _check_spec_table() -> None:
    if set(SPECS) != set(EXPECTED_DIMS):
        raise RuntimeError("SPECS and EXPECTED_DIMS have different keys")
    for spec, expected in EXPECTED_DIMS.items():
        actual = spec_dim(spec)
        if actual != expected:
            raise RuntimeError(f"spec {spec!r}: expected {expected} dims, computed {actual}")
        if len(spec_columns(spec, {"g": [""] * N_G, "c": [""] * N_C, "cond": [""] * N_COND,
                                   "stats": [""] * len(STATS_NAMES), "stats_extra": [""] * len(STATS_EXTRA_NAMES)})) != expected:
            raise RuntimeError(f"spec {spec!r}: column count != {expected}")


# --------------------------------------------------------------------------- #
# Row statistics
# --------------------------------------------------------------------------- #
def row_statistics_extra(matrix: np.ndarray, prefix: str) -> tuple[np.ndarray, list[str]]:
    """Per-row distribution stats: q10..q90, iqr, frac_zero, frac_pos, l2, mad.

    Computed in float64 on the raw g/c matrix; constant rows cannot produce NaN
    here, but ``nan_to_num`` is applied defensively to mirror ``row_statistics``.
    """
    values = np.asarray(matrix, dtype=np.float64)
    q10, q25, q50, q75, q90 = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
    mean = values.mean(axis=1)
    feats = [
        q10,
        q25,
        q50,
        q75,
        q90,
        q75 - q25,
        np.mean(np.abs(values) < 1e-8, axis=1),
        np.mean(values > 0, axis=1),
        np.sqrt(np.mean(values**2, axis=1)),
        np.mean(np.abs(values - mean[:, None]), axis=1),
    ]
    out = np.column_stack(feats).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out, [f"stats_extra_{prefix}_{name}" for name in EXTRA_STAT_NAMES]


def compute_row_stats(data: dict[str, Any]) -> dict[str, Any]:
    """Compute row stats for train+test once per split (fold-independent)."""
    g_train, c_train = data["g_train"], data["c_train"]
    g_test, c_test = data["g_test"], data["c_test"]

    stats_g_tr, names_g = row_statistics(g_train, "g")
    stats_c_tr, names_c = row_statistics(c_train, "c")
    stats_g_te, _ = row_statistics(g_test, "g")
    stats_c_te, _ = row_statistics(c_test, "c")
    stats_train = np.concatenate([stats_g_tr, stats_c_tr], axis=1)
    stats_test = np.concatenate([stats_g_te, stats_c_te], axis=1)
    stats_names = names_g + names_c
    if stats_names != STATS_NAMES:
        raise RuntimeError("row_statistics names differ from STATS_NAMES")

    extra_g_tr, extra_names_g = row_statistics_extra(g_train, "g")
    extra_c_tr, extra_names_c = row_statistics_extra(c_train, "c")
    extra_g_te, _ = row_statistics_extra(g_test, "g")
    extra_c_te, _ = row_statistics_extra(c_test, "c")
    extra_train = np.concatenate([extra_g_tr, extra_c_tr], axis=1)
    extra_test = np.concatenate([extra_g_te, extra_c_te], axis=1)
    extra_names = extra_names_g + extra_names_c
    if extra_names != STATS_EXTRA_NAMES:
        raise RuntimeError("row_statistics_extra names differ from STATS_EXTRA_NAMES")

    return {
        "stats": {"train": stats_train, "test": stats_test, "names": stats_names},
        "stats_extra": {"train": extra_train, "test": extra_test, "names": extra_names},
    }


# --------------------------------------------------------------------------- #
# Fold components
# --------------------------------------------------------------------------- #
def fit_pca_rep(
    rep: str,
    g_train: np.ndarray,
    g_test: np.ndarray,
    c_train: np.ndarray,
    c_test: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit full PCA on fit rows of one representation and standardize scores."""
    pca_g = PCA(svd_solver="full", random_state=SEED).fit(g_train[fit_mask])
    pca_c = PCA(svd_solver="full", random_state=SEED).fit(c_train[fit_mask])

    g_scores = pca_g.transform(g_train).astype(np.float32)
    g_scores_test = pca_g.transform(g_test).astype(np.float32)
    c_scores = pca_c.transform(c_train).astype(np.float32)
    c_scores_test = pca_c.transform(c_test).astype(np.float32)

    # Standardize every component on fit rows (per-column, so prefixes are exact).
    scaler_pg = StandardScaler().fit(g_scores[fit_mask])
    scaler_pc = StandardScaler().fit(c_scores[fit_mask])

    comps = {
        f"pca_g_{rep}": scaler_pg.transform(g_scores).astype(np.float32),
        f"pca_g_{rep}_test": scaler_pg.transform(g_scores_test).astype(np.float32),
        f"pca_c_{rep}": scaler_pc.transform(c_scores).astype(np.float32),
        f"pca_c_{rep}_test": scaler_pc.transform(c_scores_test).astype(np.float32),
    }
    if rep == "raw":
        # Unstandardized raw-PCA scores, only consumed by the raw_pca_nostd spec.
        comps["pca_g_raw_nostd"] = g_scores
        comps["pca_g_raw_nostd_test"] = g_scores_test
        comps["pca_c_raw_nostd"] = c_scores
        comps["pca_c_raw_nostd_test"] = c_scores_test

    pca_objs = {
        f"pca_g_{rep}": pca_g,
        f"pca_c_{rep}": pca_c,
        f"scaler_pca_g_{rep}": scaler_pg,
        f"scaler_pca_c_{rep}": scaler_pc,
    }
    return comps, pca_objs


def compute_fold_components(
    data: dict[str, Any],
    fit_mask: np.ndarray,
    stats_bundle: dict[str, Any],
    k: int,
    split: str,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], dict[str, Any], dict[str, float]]:
    """Compute every component for one fold (all transforms fit on fit_mask)."""
    g_train, c_train = data["g_train"], data["c_train"]
    g_test, c_test = data["g_test"], data["c_test"]
    cond_train, cond_test = data["cond_train"], data["cond_test"]
    timings: dict[str, float] = {}

    # 1) StandardScaler on raw g / c.
    t0 = time.perf_counter()
    scaler_g = StandardScaler().fit(g_train[fit_mask])
    scaler_c = StandardScaler().fit(c_train[fit_mask])
    g_std = scaler_g.transform(g_train).astype(np.float32)
    g_std_test = scaler_g.transform(g_test).astype(np.float32)
    c_std = scaler_c.transform(c_train).astype(np.float32)
    c_std_test = scaler_c.transform(c_test).astype(np.float32)
    timings["std"] = time.perf_counter() - t0

    # 2) Raw values (no copy).
    g_raw, c_raw = g_train, c_train
    g_raw_test, c_raw_test = g_test, c_test

    # 3) Rank-gauss via QuantileTransformer.
    t0 = time.perf_counter()
    qt_g = QuantileTransformer(
        n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=SEED
    ).fit(g_train[fit_mask])
    qt_c = QuantileTransformer(
        n_quantiles=1000, output_distribution="normal", subsample=100000, random_state=SEED
    ).fit(c_train[fit_mask])
    g_rg = qt_g.transform(g_train).astype(np.float32)
    g_rg_test = qt_g.transform(g_test).astype(np.float32)
    c_rg = qt_c.transform(c_train).astype(np.float32)
    c_rg_test = qt_c.transform(c_test).astype(np.float32)
    timings["rg"] = time.perf_counter() - t0

    # 4) Row-stat scalers (fit rows only).
    t0 = time.perf_counter()
    scaler_stats = StandardScaler().fit(stats_bundle["stats"]["train"][fit_mask])
    stats_std = scaler_stats.transform(stats_bundle["stats"]["train"]).astype(np.float32)
    stats_std_test = scaler_stats.transform(stats_bundle["stats"]["test"]).astype(np.float32)
    scaler_stats_extra = StandardScaler().fit(stats_bundle["stats_extra"]["train"][fit_mask])
    stats_extra_std = scaler_stats_extra.transform(stats_bundle["stats_extra"]["train"]).astype(np.float32)
    stats_extra_std_test = scaler_stats_extra.transform(stats_bundle["stats_extra"]["test"]).astype(np.float32)
    timings["stats"] = time.perf_counter() - t0

    comps: dict[str, np.ndarray] = {
        "g_std": g_std,
        "g_std_test": g_std_test,
        "c_std": c_std,
        "c_std_test": c_std_test,
        "g_raw": g_raw,
        "g_raw_test": g_raw_test,
        "c_raw": c_raw,
        "c_raw_test": c_raw_test,
        "g_rg": g_rg,
        "g_rg_test": g_rg_test,
        "c_rg": c_rg,
        "c_rg_test": c_rg_test,
        "cond": cond_train,
        "cond_test": cond_test,
        "stats": stats_std,
        "stats_test": stats_std_test,
        "stats_extra": stats_extra_std,
        "stats_extra_test": stats_extra_std_test,
    }
    pca_objs: dict[str, Any] = {}
    reps = (
        ("std", g_std, g_std_test, c_std, c_std_test),
        ("raw", g_raw, g_raw_test, c_raw, c_raw_test),
        ("rg", g_rg, g_rg_test, c_rg, c_rg_test),
    )
    for rep, g_tr, g_te, c_tr, c_te in reps:
        t0 = time.perf_counter()
        rep_comps, rep_pca = fit_pca_rep(rep, g_tr, g_te, c_tr, c_te, fit_mask)
        comps.update(rep_comps)
        pca_objs.update(rep_pca)
        timings[f"pca_{rep}"] = time.perf_counter() - t0

    payload: dict[str, Any] = {
        "split": split,
        "round": int(k),
        "fold": int(k),
        "protocol": PROTOCOL,
        "seed": SEED,
        "fit_mask": fit_mask,
        "n_fit": int(fit_mask.sum()),
        "n_val_test": int((~fit_mask).sum()),
        "scaler_g": scaler_g,
        "scaler_c": scaler_c,
        "qt_g": qt_g,
        "qt_c": qt_c,
        **pca_objs,
        "scaler_stats": scaler_stats,
        "scaler_stats_extra": scaler_stats_extra,
        "g_cols": list(data["g_cols"]),
        "c_cols": list(data["c_cols"]),
        "cond_cols": list(data["cond_names"]),
        "stats_cols": list(STATS_NAMES),
        "stats_extra_cols": list(STATS_EXTRA_NAMES),
        "pca_components": {
            "g": int(pca_objs["pca_g_std"].n_components_),
            "c": int(pca_objs["pca_c_std"].n_components_),
        },
        "pca_g_components": int(pca_objs["pca_g_std"].n_components_),
        "pca_c_components": int(pca_objs["pca_c_std"].n_components_),
    }
    return comps, _make_names(data), payload, timings


# --------------------------------------------------------------------------- #
# Spec assembly / IO
# --------------------------------------------------------------------------- #
def resolve_part(
    part: str, comps: dict[str, np.ndarray], names: dict[str, list[str]]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if part in ("g_std", "g_raw", "g_rg"):
        return comps[part], comps[part + "_test"], list(names["g"])
    if part in ("c_std", "c_raw", "c_rg"):
        return comps[part], comps[part + "_test"], list(names["c"])
    if part in ("cond", "stats", "stats_extra"):
        return comps[part], comps[part + "_test"], list(names[part])
    match = _PCA_PART_RE.fullmatch(part)
    if match is None:
        raise ValueError(f"unknown feature part: {part!r}")
    group, rep, n_comp = match.group(1), match.group(2), int(match.group(3))
    key = f"pca_{group}_{rep}"
    if key not in comps:
        raise KeyError(f"component {key!r} not available for part {part!r}")
    train = comps[key][:, :n_comp]
    test = comps[key + "_test"][:, :n_comp]
    return train, test, [f"pca_{group}_{rep}_{i}" for i in range(n_comp)]


def assemble_spec(
    spec: str, comps: dict[str, np.ndarray], names: dict[str, list[str]]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    columns: list[str] = []
    for part in SPECS[spec]:
        train, test, part_cols = resolve_part(part, comps, names)
        train_parts.append(train)
        test_parts.append(test)
        columns.extend(part_cols)
    X = np.concatenate(train_parts, axis=1).astype(np.float32, copy=False)
    X_test = np.concatenate(test_parts, axis=1).astype(np.float32, copy=False)
    return X, X_test, columns


def validate_arrays(spec: str, k: int, X: np.ndarray, X_test: np.ndarray, columns: list[str]) -> None:
    dim = len(columns)
    if X.shape != (N_TRT, dim):
        raise RuntimeError(f"{spec}/round_{k}: X shape {X.shape} != {(N_TRT, dim)}")
    if X_test.shape != (N_TEST, dim):
        raise RuntimeError(f"{spec}/round_{k}: X_test shape {X_test.shape} != {(N_TEST, dim)}")
    if X.dtype != np.float32 or X_test.dtype != np.float32:
        raise RuntimeError(f"{spec}/round_{k}: dtype {X.dtype}/{X_test.dtype} != float32")
    if not np.isfinite(X).all():
        raise RuntimeError(f"{spec}/round_{k}: X contains NaN/inf")
    if not np.isfinite(X_test).all():
        raise RuntimeError(f"{spec}/round_{k}: X_test contains NaN/inf")


def save_npz_atomic(
    path: Path,
    X: np.ndarray,
    X_test: np.ndarray,
    sig_id: np.ndarray,
    test_sig_id: np.ndarray,
    is_trt: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(
                fh,
                X=X,
                X_test=X_test,
                sig_id=sig_id,
                test_sig_id=test_sig_id,
                is_trt=is_trt,
            )
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def save_pickle_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build_split(
    split: str,
    folds_path: Path,
    data: dict[str, Any],
    out_dir: Path,
    selected_specs: list[str],
    force: bool,
    logger: SplitLogger,
) -> tuple[dict[int, dict[str, int]], float]:
    outer_fold = data["folds"]["outer_fold"].to_numpy()
    train_sig_id = np.asarray(data["train_sig_id"]).astype(str)
    test_sig_id = np.asarray(data["test_sig_id"]).astype(str)
    is_trt = np.asarray(data["test_is_trt"], dtype=bool)

    fold_counts: dict[int, dict[str, int]] = {}
    jobs: list[dict[str, Any]] = []
    for k in range(N_FOLDS):
        fit_mask = outer_fold != k
        fold_counts[k] = {"n_fit": int(fit_mask.sum()), "n_val_test": int((~fit_mask).sum())}
        paths = {spec: out_dir / spec / f"round_{k}.npz" for spec in selected_specs}
        missing = [spec for spec in selected_specs if force or not paths[spec].is_file()]
        trans_path = out_dir / "transformers" / f"fold_{k}.pkl"
        need_trans = force or not trans_path.exists()
        jobs.append(
            {
                "k": k,
                "fit_mask": fit_mask,
                "paths": paths,
                "missing": missing,
                "trans_path": trans_path,
                "need_trans": need_trans,
                "need": bool(missing) or need_trans,
            }
        )

    stats_bundle: dict[str, Any] | None = None
    if any(job["need"] for job in jobs):
        t0 = time.perf_counter()
        stats_bundle = compute_row_stats(data)
        logger(
            f"row stats: stats={stats_bundle['stats']['train'].shape[1]}d "
            f"stats_extra={stats_bundle['stats_extra']['train'].shape[1]}d "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    build_t0 = time.perf_counter()
    for job in jobs:
        k = job["k"]
        if not job["need"]:
            logger(
                f"[fold {k}] skip (all {len(selected_specs)} selected specs + transformer exist; "
                f"fit={fold_counts[k]['n_fit']} val+test={fold_counts[k]['n_val_test']})"
            )
            continue
        t_fold = time.perf_counter()
        logger(
            f"[fold {k}] build | fit={fold_counts[k]['n_fit']} val+test={fold_counts[k]['n_val_test']} "
            f"| missing_specs={len(job['missing'])}/{len(selected_specs)} "
            f"need_transformer={job['need_trans']}"
        )
        comps, names, payload, timings = compute_fold_components(
            data, job["fit_mask"], stats_bundle, k, split
        )
        logger(
            f"[fold {k}] components ({time.perf_counter() - t_fold:.1f}s): "
            + " ".join(f"{key}={val:.1f}s" for key, val in timings.items())
        )

        t_specs = time.perf_counter()
        for spec in job["missing"]:
            t_one = time.perf_counter()
            X, X_test, columns = assemble_spec(spec, comps, names)
            validate_arrays(spec, k, X, X_test, columns)
            save_npz_atomic(job["paths"][spec], X, X_test, train_sig_id, test_sig_id, is_trt)
            logger(
                f"[fold {k}]   wrote {spec} ({X.shape[1]}d, {time.perf_counter() - t_one:.1f}s)"
            )
            del X, X_test
        logger(
            f"[fold {k}] specs written: {len(job['missing'])} "
            f"({time.perf_counter() - t_specs:.1f}s)"
        )

        if job["need_trans"]:
            t0 = time.perf_counter()
            save_pickle_atomic(job["trans_path"], payload)
            logger(
                f"[fold {k}] transformer -> {job['trans_path'].name} "
                f"({time.perf_counter() - t0:.1f}s)"
            )
        logger(f"[fold {k}] done ({time.perf_counter() - t_fold:.1f}s)")
        del comps, payload
        gc.collect()

    return fold_counts, time.perf_counter() - build_t0


# --------------------------------------------------------------------------- #
# Manifests
# --------------------------------------------------------------------------- #
def _spec_manifest(
    split: str,
    spec: str,
    folds_file: str,
    names: dict[str, list[str]],
    fold_counts: dict[int, dict[str, int]],
    created: str,
) -> dict[str, Any]:
    dim = spec_dim(spec)
    columns = spec_columns(spec, names)
    if len(columns) != dim:
        raise RuntimeError(f"manifest columns for {spec}: {len(columns)} != {dim}")
    return {
        "split": split,
        "spec": spec,
        "n_features": dim,
        "parts": list(SPECS[spec]),
        "columns": columns,
        "protocol": PROTOCOL,
        "folds_file": folds_file,
        "n_trt": N_TRT,
        "n_test": N_TEST,
        "n_test_trt": N_TEST_TRT,
        "rounds": list(range(N_FOLDS)),
        "files": {str(k): f"round_{k}.npz" for k in range(N_FOLDS)},
        "fit_counts": {str(k): dict(fold_counts[k]) for k in range(N_FOLDS)},
        "dtype": "float32",
        "created": created,
    }


def write_manifests(
    split: str,
    folds_path: Path,
    data: dict[str, Any],
    out_dir: Path,
    selected_specs: list[str],
    fold_counts: dict[int, dict[str, int]],
    build_seconds: float,
    force: bool,
    logger: SplitLogger,
) -> dict[str, Any]:
    names = _make_names(data)
    folds_file = _relpath(folds_path)
    now = time.strftime("%Y-%m-%d %H:%M:%S")

    rewritten = 0
    for spec in selected_specs:
        spec_dir = out_dir / spec
        if not all((spec_dir / f"round_{k}.npz").is_file() for k in range(N_FOLDS)):
            logger(f"[manifest] skip {spec}: incomplete round files")
            continue
        manifest_path = spec_dir / "manifest.json"
        need = force or not manifest_path.is_file()
        if not need:
            try:
                old = json.loads(manifest_path.read_text(encoding="utf-8"))
                need = (
                    old.get("n_features") != spec_dim(spec)
                    or old.get("parts") != SPECS[spec]
                    or len(old.get("columns", [])) != spec_dim(spec)
                    or old.get("n_trt") != N_TRT
                    or old.get("n_test") != N_TEST
                    or old.get("n_test_trt") != N_TEST_TRT
                    or old.get("folds_file") != folds_file
                )
            except Exception:
                need = True
        if need:
            manifest = _spec_manifest(split, spec, folds_file, names, fold_counts, now)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            rewritten += 1

    present = [
        spec
        for spec in SPECS
        if all((out_dir / spec / f"round_{k}.npz").is_file() for k in range(N_FOLDS))
    ]
    top_path = out_dir / "manifest.json"
    old_top: dict[str, Any] = {}
    if top_path.is_file():
        try:
            old_top = json.loads(top_path.read_text(encoding="utf-8"))
        except Exception:
            old_top = {}
    # A no-op resume (everything already present) must not erase the original
    # build timestamp / build time recorded by the run that produced the cache.
    no_op = build_seconds <= 0.01
    top = {
        "split": split,
        "folds_file": folds_file,
        "protocol": PROTOCOL,
        "n_trt": N_TRT,
        "n_test": N_TEST,
        "n_test_trt": N_TEST_TRT,
        "n_folds": N_FOLDS,
        "spec_list": present,
        "specs": {
            spec: {
                "n_features": spec_dim(spec),
                "parts": list(SPECS[spec]),
                "manifest": f"{spec}/manifest.json",
            }
            for spec in present
        },
        "dims": {spec: spec_dim(spec) for spec in present},
        "folds": {str(k): dict(fold_counts[k]) for k in range(N_FOLDS)},
        "g_columns": N_G,
        "c_columns": N_C,
        "cond_columns": list(names["cond"]),
        "stats_columns": list(STATS_NAMES),
        "stats_extra_columns": list(STATS_EXTRA_NAMES),
        "pca": {"g_components": N_G, "c_components": N_C},
        "transformers": {str(k): f"transformers/fold_{k}.pkl" for k in range(N_FOLDS)},
        "created": old_top.get("created", now) if no_op else now,
        "build_seconds": (
            old_top.get("build_seconds", round(build_seconds, 2)) if no_op else round(build_seconds, 2)
        ),
        "updated": now,
    }
    top_path.write_text(json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")
    logger(f"[manifest] present specs={len(present)}; per-spec manifests rewritten={rewritten}")
    return top


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
_STD_LAYOUT: dict[str, tuple[slice, str]] = {
    "g": (slice(0, 772), "g"),
    "c": (slice(772, 872), "c"),
    "cond": (slice(872, 876), "cond"),
    "pca_g": (slice(876, 926), "pca_g"),
    "pca_c": (slice(926, 941), "pca_c"),
    "stats": (slice(941, 953), "stats"),
}
_CNN_LAYOUT: dict[str, tuple[slice, str]] = {
    "g": (slice(0, 772), "g"),
    "c": (slice(772, 872), "c"),
    "pca_g": (slice(872, 922), "pca_g"),
    "pca_c": (slice(922, 937), "pca_c"),
    "stats": (slice(937, 949), "stats"),
    "cond": (slice(949, 953), "cond"),
}


def _fit_standardization_stats(
    X: np.ndarray, fit_mask: np.ndarray, sl: slice
) -> tuple[float, float]:
    """Max |fit-row mean| and max |fit-row std - 1| (over non-constant cols)."""
    values = X[fit_mask, sl]
    mean_abs = float(np.max(np.abs(values.mean(axis=0))))
    std = values.std(axis=0)
    valid = std > 1e-6
    std_dev = float(np.max(np.abs(std[valid] - 1.0))) if bool(valid.any()) else 0.0
    return mean_abs, std_dev


class _LazySpecFold:
    """On-demand reader for one fold's spec files (keeps verification memory low)."""

    def __init__(self, out_dir: Path, k: int, specs: list[str]) -> None:
        self.out_dir = Path(out_dir)
        self.k = int(k)
        self.specs = set(specs)

    def _path(self, name: str) -> Path:
        return self.out_dir / name / f"round_{self.k}.npz"

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self.specs and self._path(name).is_file()

    def __getitem__(self, name: str) -> dict[str, np.ndarray]:
        with np.load(self._path(name), allow_pickle=False) as z:
            return {key: z[key] for key in ("X", "X_test", "sig_id", "test_sig_id", "is_trt")}


def verify_split(
    split: str,
    folds_path: Path,
    data: dict[str, Any],
    out_dir: Path,
    specs: list[str],
    logger: SplitLogger,
    ref_e_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify shapes, finiteness, ordering, layouts and (for E) existing cache."""
    t_start = time.perf_counter()
    outer_fold = data["folds"]["outer_fold"].to_numpy()
    expected_sig = np.asarray(data["train_sig_id"]).astype(str)
    expected_test_sig = np.asarray(data["test_sig_id"]).astype(str)
    expected_is_trt = np.asarray(data["test_is_trt"], dtype=bool)
    failures: list[str] = []
    internal: dict[str, float] = {}
    standard: dict[str, float] = {}
    nostd: dict[str, float] = {}
    e_per_fold: dict[str, dict[str, dict[str, Any]]] = {"std_pca_stats": {}, "cnn_953": {}}
    e_overall: dict[str, float] = {"std_pca_stats": 0.0, "cnn_953": 0.0}
    e_meta_ok: dict[str, bool] = {"std_pca_stats": True, "cnn_953": True}
    ref_dir = ref_e_dir if ref_e_dir is not None else (ROOT / "results" / "features_E")
    do_e_ref = split == "E" and ref_dir.is_dir()
    n_checked = 0
    n_expected = len(specs) * N_FOLDS

    # ---- manifest checks (cheap) ----
    folds_file = _relpath(folds_path)
    top_path = out_dir / "manifest.json"
    if not top_path.is_file():
        failures.append("missing top-level manifest.json")
    else:
        try:
            top = json.loads(top_path.read_text(encoding="utf-8"))
            if top.get("split") != split:
                failures.append(f"top manifest split={top.get('split')!r} != {split!r}")
            if top.get("folds_file") != folds_file:
                failures.append(f"top manifest folds_file={top.get('folds_file')!r} != {folds_file!r}")
            for spec in specs:
                if spec_dim(spec) not in [top.get("dims", {}).get(spec)]:
                    failures.append(f"top manifest dims missing/wrong for {spec}")
        except Exception as exc:
            failures.append(f"top manifest unreadable: {type(exc).__name__}: {exc}")

    for spec in specs:
        manifest_path = out_dir / spec / "manifest.json"
        if not manifest_path.is_file():
            failures.append(f"missing manifest: {spec}/manifest.json")
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            checks = [
                (manifest.get("split") == split, "split"),
                (manifest.get("spec") == spec, "spec"),
                (manifest.get("n_features") == spec_dim(spec), "n_features"),
                (manifest.get("parts") == SPECS[spec], "parts"),
                (len(manifest.get("columns", [])) == spec_dim(spec), "columns length"),
                (manifest.get("protocol") == PROTOCOL, "protocol"),
                (manifest.get("folds_file") == folds_file, "folds_file"),
                (manifest.get("n_trt") == N_TRT, "n_trt"),
                (manifest.get("n_test") == N_TEST, "n_test"),
                (manifest.get("n_test_trt") == N_TEST_TRT, "n_test_trt"),
            ]
            for ok, field in checks:
                if not ok:
                    failures.append(f"{spec}/manifest.json: bad {field}")
        except Exception as exc:
            failures.append(f"{spec}/manifest.json unreadable: {type(exc).__name__}: {exc}")

    # ---- per-fold checks ----
    for k in range(N_FOLDS):
        fit_mask = outer_fold != k
        # Lazy reader: specs are loaded on demand and released after each check,
        # so verification stays well under ~1 GB even when other jobs are running.
        fold = _LazySpecFold(out_dir, k, specs)
        for spec in specs:
            path = out_dir / spec / f"round_{k}.npz"
            if not path.is_file():
                failures.append(f"missing: {spec}/round_{k}.npz")
                continue
            try:
                with np.load(path, allow_pickle=False) as z:
                    missing_keys = {"X", "X_test", "sig_id", "test_sig_id", "is_trt"} - set(z.files)
                    if missing_keys:
                        failures.append(f"{spec}/round_{k}.npz: missing keys {sorted(missing_keys)}")
                        continue
                    item = {key: z[key] for key in ("X", "X_test", "sig_id", "test_sig_id", "is_trt")}
            except Exception as exc:
                failures.append(f"{spec}/round_{k}.npz: {type(exc).__name__}: {exc}")
                continue

            n_checked += 1
            X = item["X"]
            X_test = item["X_test"]
            dim = spec_dim(spec)
            if X.shape != (N_TRT, dim):
                failures.append(f"{spec}/round_{k}: X shape {X.shape} != {(N_TRT, dim)}")
            if X_test.shape != (N_TEST, dim):
                failures.append(f"{spec}/round_{k}: X_test shape {X_test.shape} != {(N_TEST, dim)}")
            if X.dtype != np.float32 or X_test.dtype != np.float32:
                failures.append(f"{spec}/round_{k}: dtype {X.dtype}/{X_test.dtype} != float32")
            if not np.isfinite(X).all():
                failures.append(f"{spec}/round_{k}: X contains NaN/inf")
            if not np.isfinite(X_test).all():
                failures.append(f"{spec}/round_{k}: X_test contains NaN/inf")
            if not np.array_equal(item["sig_id"], expected_sig):
                failures.append(f"{spec}/round_{k}: sig_id order mismatch")
            if not np.array_equal(item["test_sig_id"], expected_test_sig):
                failures.append(f"{spec}/round_{k}: test_sig_id order mismatch")
            if not np.array_equal(item["is_trt"], expected_is_trt):
                failures.append(f"{spec}/round_{k}: is_trt mismatch")
            if int(np.asarray(item["is_trt"]).sum()) != N_TEST_TRT:
                failures.append(f"{spec}/round_{k}: is_trt.sum != {N_TEST_TRT}")
            del item, X, X_test

        def _record(key: str, value: float | None) -> None:
            if value is not None:
                internal[key] = max(internal.get(key, 0.0), float(value))

        def _maxdiff(
            a_name: str,
            b_name: str,
            a_sl: slice | None = None,
            b_sl: slice | None = None,
        ) -> float | None:
            if a_name not in fold or b_name not in fold:
                return None
            a, b = fold[a_name], fold[b_name]
            a_tr = a["X"][:, a_sl] if a_sl is not None else a["X"]
            a_te = a["X_test"][:, a_sl] if a_sl is not None else a["X_test"]
            b_tr = b["X"][:, b_sl] if b_sl is not None else b["X"]
            b_te = b["X_test"][:, b_sl] if b_sl is not None else b["X_test"]
            return max(float(np.max(np.abs(a_tr - b_tr))), float(np.max(np.abs(a_te - b_te))))

        # raw spec must equal raw inputs (g, c, cond)
        if "raw" in fold:
            X, X_test = fold["raw"]["X"], fold["raw"]["X_test"]
            _record(
                "raw__vs__inputs",
                max(
                    float(np.max(np.abs(X[:, :772] - data["g_train"]))),
                    float(np.max(np.abs(X[:, 772:872] - data["c_train"]))),
                    float(np.max(np.abs(X[:, 872:876] - data["cond_train"]))),
                    float(np.max(np.abs(X_test[:, :772] - data["g_test"]))),
                    float(np.max(np.abs(X_test[:, 772:872] - data["c_test"]))),
                    float(np.max(np.abs(X_test[:, 872:876] - data["cond_test"]))),
                ),
            )

        # CNN aliases and reordered 953 / 973 layouts
        for a, b in (
            ("cnn_raw", "raw"),
            ("cnn_std", "std"),
            ("cnn_rg", "rg"),
            ("cnn_raw_stats", "raw_stats"),
            ("cnn_raw_stats_extra", "raw_stats_extra"),
        ):
            _record(f"{a}__vs__{b}", _maxdiff(a, b))

        if "cnn_953" in fold and "std_pca_stats" in fold:
            s, c = fold["std_pca_stats"], fold["cnn_953"]
            re_tr = np.concatenate(
                [s["X"][:, 0:872], s["X"][:, 876:941], s["X"][:, 941:953], s["X"][:, 872:876]], axis=1
            )
            re_te = np.concatenate(
                [s["X_test"][:, 0:872], s["X_test"][:, 876:941], s["X_test"][:, 941:953], s["X_test"][:, 872:876]],
                axis=1,
            )
            _record(
                "cnn_953__vs__std_pca_stats_reorder",
                max(float(np.max(np.abs(c["X"] - re_tr))), float(np.max(np.abs(c["X_test"] - re_te)))),
            )

        if "cnn_std_pca_stats_extra" in fold and "std_pca_stats_extra" in fold:
            s, c = fold["std_pca_stats_extra"], fold["cnn_std_pca_stats_extra"]
            re_tr = np.concatenate(
                [s["X"][:, 0:872], s["X"][:, 876:953], s["X"][:, 953:973], s["X"][:, 872:876]], axis=1
            )
            re_te = np.concatenate(
                [s["X_test"][:, 0:872], s["X_test"][:, 876:953], s["X_test"][:, 953:973], s["X_test"][:, 872:876]],
                axis=1,
            )
            _record(
                "cnn_std_pca_stats_extra__vs__std_pca_stats_extra_reorder",
                max(float(np.max(np.abs(c["X"] - re_tr))), float(np.max(np.abs(c["X_test"] - re_te)))),
            )

        # slice / prefix relations between overlapping specs
        _record("std_pca__vs__std_pca_stats_pca", _maxdiff("std_pca", "std_pca_stats", slice(0, 65), slice(876, 941)))
        _record("std_pca__vs__std_pca_stats_cond", _maxdiff("std_pca", "std_pca_stats", slice(65, 69), slice(872, 876)))
        _record("raw_pca__vs__raw_pca_stats_pca", _maxdiff("raw_pca", "raw_pca_stats", slice(0, 65), slice(0, 65)))
        _record("raw_pca__vs__raw_pca_stats_cond", _maxdiff("raw_pca", "raw_pca_stats", slice(65, 69), slice(77, 81)))
        _record("rg_pca__vs__rg_pca_stats_pca", _maxdiff("rg_pca", "rg_pca_stats", slice(0, 65), slice(0, 65)))
        _record("rg_pca__vs__rg_pca_stats_cond", _maxdiff("rg_pca", "rg_pca_stats", slice(65, 69), slice(77, 81)))
        _record("raw_pca256_stats__vs__raw_pca_g", _maxdiff("raw_pca256_stats", "raw_pca", slice(0, 50), slice(0, 50)))
        _record("raw_pca256_stats__vs__raw_pca_c", _maxdiff("raw_pca256_stats", "raw_pca", slice(200, 215), slice(50, 65)))
        _record("raw_pca256_stats__vs__raw_pca_cond", _maxdiff("raw_pca256_stats", "raw_pca", slice(252, 256), slice(65, 69)))
        _record("std_pca256_stats__vs__std_pca_g", _maxdiff("std_pca256_stats", "std_pca", slice(0, 50), slice(0, 50)))
        _record("std_pca256_stats__vs__std_pca_c", _maxdiff("std_pca256_stats", "std_pca", slice(200, 215), slice(50, 65)))
        _record("std_pca256_stats__vs__std_pca_cond", _maxdiff("std_pca256_stats", "std_pca", slice(252, 256), slice(65, 69)))
        _record("raw_pca_g100_c20__vs__raw_pca_g", _maxdiff("raw_pca_g100_c20", "raw_pca", slice(0, 50), slice(0, 50)))
        _record("raw_pca_g100_c20__vs__raw_pca_c", _maxdiff("raw_pca_g100_c20", "raw_pca", slice(100, 115), slice(50, 65)))
        _record("raw_pca_g100_c20__vs__raw_pca_cond", _maxdiff("raw_pca_g100_c20", "raw_pca", slice(120, 124), slice(65, 69)))
        _record("raw_pca_g30_c10__vs__raw_pca_g", _maxdiff("raw_pca_g30_c10", "raw_pca", slice(0, 30), slice(0, 30)))
        _record("raw_pca_g30_c10__vs__raw_pca_c", _maxdiff("raw_pca_g30_c10", "raw_pca", slice(30, 40), slice(50, 60)))
        _record("raw_pca_g30_c10__vs__raw_pca_cond", _maxdiff("raw_pca_g30_c10", "raw_pca", slice(40, 44), slice(65, 69)))
        _record(
            "raw_pca_stats_extra__vs__raw_pca_stats_prefix",
            _maxdiff("raw_pca_stats_extra", "raw_pca_stats", slice(0, 77), slice(0, 77)),
        )
        _record(
            "raw_pca_stats_extra__vs__raw_pca_stats_cond",
            _maxdiff("raw_pca_stats_extra", "raw_pca_stats", slice(97, 101), slice(77, 81)),
        )
        _record(
            "std_pca_stats_extra__vs__std_pca_stats_prefix",
            _maxdiff("std_pca_stats_extra", "std_pca_stats", slice(0, 953), slice(0, 953)),
        )
        _record("raw_stats__vs__raw_prefix", _maxdiff("raw_stats", "raw", slice(0, 872), slice(0, 872)))
        _record("raw_stats__vs__raw_cond", _maxdiff("raw_stats", "raw", slice(884, 888), slice(872, 876)))
        _record(
            "raw_stats_extra__vs__raw_stats_prefix",
            _maxdiff("raw_stats_extra", "raw_stats", slice(0, 884), slice(0, 884)),
        )
        _record(
            "raw_stats_extra__vs__raw_stats_cond",
            _maxdiff("raw_stats_extra", "raw_stats", slice(904, 908), slice(884, 888)),
        )

        # Fit-row standardization check for std_pca_stats.
        if "std_pca_stats" in fold:
            X = fold["std_pca_stats"]["X"]
            for part, sl in (
                ("g_std", slice(0, 772)),
                ("c_std", slice(772, 872)),
                ("pca_g_std", slice(876, 926)),
                ("pca_c_std", slice(926, 941)),
                ("stats", slice(941, 953)),
            ):
                mean_abs, std_dev = _fit_standardization_stats(X, fit_mask, sl)
                standard[f"{part}__fit_mean_absmax"] = max(standard.get(f"{part}__fit_mean_absmax", 0.0), mean_abs)
                standard[f"{part}__fit_std_dev_from_1"] = max(
                    standard.get(f"{part}__fit_std_dev_from_1", 0.0), std_dev
                )

        # raw_pca standardized vs raw_pca_nostd unstandardized.
        if "raw_pca" in fold and "raw_pca_nostd" in fold:
            for spec_name in ("raw_pca", "raw_pca_nostd"):
                X = fold[spec_name]["X"]
                for label, sl in (("g50", slice(0, 50)), ("c15", slice(50, 65))):
                    mean_abs, std_dev = _fit_standardization_stats(X, fit_mask, sl)
                    nostd[f"{spec_name}__{label}_fit_mean_absmax"] = max(
                        nostd.get(f"{spec_name}__{label}_fit_mean_absmax", 0.0), mean_abs
                    )
                    nostd[f"{spec_name}__{label}_fit_std_dev_from_1"] = max(
                        nostd.get(f"{spec_name}__{label}_fit_std_dev_from_1", 0.0), std_dev
                    )

        # E reference comparison (existing results/features_E 4+1 cache).
        if do_e_ref:
            for spec_name, layout in (("std_pca_stats", _STD_LAYOUT), ("cnn_953", _CNN_LAYOUT)):
                if spec_name not in fold:
                    continue
                ref_trt_path = ref_dir / f"round_{k}_trt.npz"
                ref_test_path = ref_dir / f"round_{k}_test.npz"
                if not (ref_trt_path.is_file() and ref_test_path.is_file()):
                    failures.append(f"E reference missing for round_{k}: {ref_trt_path.name}/{ref_test_path.name}")
                    continue
                with np.load(ref_trt_path, allow_pickle=False) as ref_trt, np.load(
                    ref_test_path, allow_pickle=False
                ) as ref_test:
                    item = fold[spec_name]
                    X = item["X"]
                    X_test = item["X_test"]
                    fold_parts: dict[str, dict[str, float]] = {}
                    for part, (sl, key) in layout.items():
                        d_tr = float(np.max(np.abs(X[:, sl] - ref_trt[key])))
                        d_te = float(np.max(np.abs(X_test[:, sl] - ref_test[key])))
                        fold_parts[part] = {"train": d_tr, "test": d_te}
                        e_overall[spec_name] = max(e_overall[spec_name], d_tr, d_te)
                    meta_ok = bool(
                        np.array_equal(item["sig_id"], ref_trt["sig_id"])
                        and np.array_equal(item["test_sig_id"], ref_test["sig_id"])
                        and np.array_equal(item["is_trt"], ref_test["is_trt"])
                    )
                    e_meta_ok[spec_name] = e_meta_ok[spec_name] and meta_ok
                    if not meta_ok:
                        failures.append(f"E reference metadata mismatch for {spec_name}/round_{k}")
                    e_per_fold[spec_name][str(k)] = {
                        "parts": fold_parts,
                        "train_max_abs": max(v["train"] for v in fold_parts.values()),
                        "test_max_abs": max(v["test"] for v in fold_parts.values()),
                        "max_abs": max(max(v["train"], v["test"]) for v in fold_parts.values()),
                    }
                    del item, X, X_test

        del fold
        gc.collect()

    # ---- aggregate verdicts ----
    internal_ok = all(value <= 1e-6 for value in internal.values())
    standard_ok = all(value <= 1e-4 for value in standard.values())

    nostd_ok = True
    if nostd:
        required = (
            "raw_pca__g50_fit_mean_absmax",
            "raw_pca__g50_fit_std_dev_from_1",
            "raw_pca__c15_fit_mean_absmax",
            "raw_pca__c15_fit_std_dev_from_1",
            "raw_pca_nostd__g50_fit_mean_absmax",
            "raw_pca_nostd__g50_fit_std_dev_from_1",
        )
        if all(key in nostd for key in required):
            nostd_ok = bool(
                nostd["raw_pca__g50_fit_mean_absmax"] < 1e-4
                and nostd["raw_pca__g50_fit_std_dev_from_1"] < 1e-4
                and nostd["raw_pca__c15_fit_mean_absmax"] < 1e-4
                and nostd["raw_pca__c15_fit_std_dev_from_1"] < 1e-4
                and nostd["raw_pca_nostd__g50_fit_mean_absmax"] < 1e-4
                and nostd["raw_pca_nostd__g50_fit_std_dev_from_1"] > 1e-3
            )

    e_ref_report: dict[str, Any] = {}
    if do_e_ref:
        for spec_name in ("std_pca_stats", "cnn_953"):
            if e_per_fold[spec_name]:
                overall = e_overall[spec_name]
                e_ref_report[spec_name] = {
                    "reference_dir": _relpath(ref_dir),
                    "overall_max_abs": overall,
                    "tolerance": 1e-5,
                    "metadata_match": bool(e_meta_ok[spec_name]),
                    "pass": bool(overall < 1e-5 and e_meta_ok[spec_name]),
                    "per_fold": e_per_fold[spec_name],
                }

    report: dict[str, Any] = {
        "split": split,
        "folds_file": folds_file,
        "specs": list(specs),
        "basic": {
            "files_checked": n_checked,
            "files_expected": n_expected,
            "n_failures": len(failures),
            "ok": bool(n_checked == n_expected and not failures),
        },
        "failures": failures,
        "internal": dict(sorted(internal.items())),
        "internal_ok": bool(internal_ok),
        "standardization": dict(sorted(standard.items())),
        "standardization_ok": bool(standard_ok),
        "nostd_check": dict(sorted(nostd.items())),
        "nostd_ok": bool(nostd_ok),
        "e_reference": e_ref_report,
        "seconds": round(time.perf_counter() - t_start, 2),
    }
    report["pass"] = bool(
        report["basic"]["ok"]
        and internal_ok
        and standard_ok
        and nostd_ok
        and all(info.get("pass", False) for info in e_ref_report.values())
    )

    # ---- log ----
    logger(f"[verify] basic: {n_checked}/{n_expected} files, failures={len(failures)}")
    if failures:
        for item in failures[:20]:
            logger(f"[verify]   FAILURE: {item}")
        if len(failures) > 20:
            logger(f"[verify]   ... {len(failures) - 20} more failures")
    if internal:
        worst_key, worst_val = max(internal.items(), key=lambda kv: kv[1])
        logger(
            f"[verify] internal consistency: {len(internal)} checks, worst={worst_key} "
            f"max_abs={worst_val:.3e}, ok={internal_ok}"
        )
    if standard:
        worst_key, worst_val = max(standard.items(), key=lambda kv: kv[1])
        logger(
            f"[verify] fit-row standardization: {len(standard)} checks, worst={worst_key} "
            f"{worst_val:.3e}, ok={standard_ok}"
        )
    if nostd:
        logger(
            "[verify] nostd: raw_pca g50 std_dev_from_1="
            f"{nostd.get('raw_pca__g50_fit_std_dev_from_1', 0.0):.2e}, "
            "raw_pca_nostd g50 std_dev_from_1="
            f"{nostd.get('raw_pca_nostd__g50_fit_std_dev_from_1', 0.0):.3e}, ok={nostd_ok}"
        )
    for spec_name, info in e_ref_report.items():
        logger(
            f"[verify] E vs existing features_E | {spec_name}: overall max abs diff = "
            f"{info['overall_max_abs']:.3e} (tolerance 1e-5, pass={info['pass']})"
        )
        for fold_id, fold_info in info["per_fold"].items():
            parts_txt = " ".join(
                f"{part}={max(v['train'], v['test']):.2e}" for part, v in fold_info["parts"].items()
            )
            logger(
                f"[verify]   fold {fold_id}: train={fold_info['train_max_abs']:.3e} "
                f"test={fold_info['test_max_abs']:.3e} | {parts_txt}"
            )
    logger(f"[verify] RESULT: {'PASS' if report['pass'] else 'FAIL'} ({report['seconds']:.1f}s)")
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit-only feature cache builder for the 4+1 protocol (v4).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--splits", default="drug_group,E", help="comma list: drug_group,E")
    parser.add_argument("--specs", default="all", help="'all' or comma list of spec names")
    parser.add_argument("--out-dir", default="results/v4", help="output root (relative to repo root)")
    parser.add_argument("--force", action="store_true", help="rebuild existing round files / transformers")
    parser.add_argument("--verify", action="store_true", help="run verification after building")
    parser.add_argument("--verify-only", action="store_true", help="skip building and only verify existing caches")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _check_spec_table()

    out_base = Path(args.out_dir)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    splits = _parse_splits(args.splits)
    specs = _parse_specs(args.specs)
    if args.verify_only and args.force:
        raise SystemExit("--verify-only and --force are mutually exclusive")

    t_all = time.perf_counter()
    summary: dict[str, dict[str, Any]] = {}
    for split in splits:
        folds_path = _resolve_split_folds(split)
        out_dir = out_base / f"features_{split}"
        out_dir.mkdir(parents=True, exist_ok=True)
        logger = SplitLogger(out_dir / "_build.log", prefix=f"[{split}] ")
        logger("=" * 72)
        logger(
            f"run start | specs={specs if len(specs) <= 8 else f'{len(specs)} specs'} "
            f"force={args.force} verify={args.verify or args.verify_only} "
            f"out_dir={_relpath(out_dir)}"
        )
        t_split = time.perf_counter()
        data = ep.load_extra_data(folds_file=folds_path)
        outer_fold = data["folds"]["outer_fold"].to_numpy()
        fold_sizes = [int((outer_fold == k).sum()) for k in range(N_FOLDS)]
        logger(
            f"data loaded: train={len(data['train_sig_id'])} test={len(data['test_sig_id'])} "
            f"test_trt={int(np.asarray(data['test_is_trt']).sum())} fold_sizes={fold_sizes} "
            f"({time.perf_counter() - t_split:.1f}s)"
        )
        fold_counts = {
            k: {"n_fit": int((outer_fold != k).sum()), "n_val_test": int((outer_fold == k).sum())}
            for k in range(N_FOLDS)
        }

        build_seconds = 0.0
        if not args.verify_only:
            fold_counts, build_seconds = build_split(
                split, folds_path, data, out_dir, specs, args.force, logger
            )
            write_manifests(
                split, folds_path, data, out_dir, specs, fold_counts, build_seconds, args.force, logger
            )
            logger(f"build finished in {build_seconds:.1f}s")

        verify_report: dict[str, Any] | None = None
        if args.verify or args.verify_only:
            verify_report = verify_split(split, folds_path, data, out_dir, specs, logger)
            (out_dir / "_verify.json").write_text(
                json.dumps(verify_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
        split_seconds = time.perf_counter() - t_split
        logger(
            f"split complete in {split_seconds:.1f}s | disk={total_bytes / 1e9:.2f} GB "
            f"| verify={'PASS' if (verify_report or {}).get('pass') else ('n/a' if verify_report is None else 'FAIL')}"
        )
        summary[split] = {
            "build_seconds": round(build_seconds, 2),
            "split_seconds": round(split_seconds, 2),
            "disk_gb": round(total_bytes / 1e9, 3),
            "fold_counts": {str(k): fold_counts[k] for k in range(N_FOLDS)},
            "verify_pass": None if verify_report is None else bool(verify_report["pass"]),
        }
        del data
        gc.collect()
        logger.close()

    total_seconds = time.perf_counter() - t_all
    print("=" * 78)
    print(f"build_features_v4 finished in {total_seconds:.1f}s")
    for split, info in summary.items():
        print(
            f"  {split}: build={info['build_seconds']:.1f}s split_total={info['split_seconds']:.1f}s "
            f"disk={info['disk_gb']:.2f}GB verify_pass={info['verify_pass']}"
        )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

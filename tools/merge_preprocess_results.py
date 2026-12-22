"""Merge the preprocessing experiment CSV fragments into one table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".scratch"

SOLVER = {
    "pp_check.csv": "full",
    "pp_timing.csv": "full",
    "pp_check2.csv": "full",
    "pp_full_verify.csv": "full",
    "pp_rand_check.csv": "randomized",
    "pp_batch1.csv": "randomized",
    "pp_batch2.csv": "randomized",
    "pp_batch3.csv": "randomized",
    "pp_batch3b.csv": "randomized",
    "pp_batch4.csv": "randomized",
    "pp_batch4b.csv": "randomized",
    "pp_seed43.csv": "randomized",
    "pp_seed44.csv": "randomized",
}

frames = []
for name, solver in SOLVER.items():
    path = SCRATCH / name
    if not path.is_file():
        continue
    frame = pd.read_csv(path)
    frame["pca_solver"] = solver
    frame["source"] = name
    # Earlier fragments predate the train_seed column; they all used seed 42.
    if "train_seed" not in frame.columns:
        frame["train_seed"] = 42
    else:
        frame["train_seed"] = frame["train_seed"].fillna(42).astype(int)
    frames.append(frame)

all_rows = pd.concat(frames, ignore_index=True)
# PCA solver is irrelevant for variants that never fit a PCA.
all_rows.loc[~all_rows["variant"].str.contains("pca"), "pca_solver"] = "none"
# Drop exact duplicates (same variant, solver, seed, score) keeping the first.
all_rows = all_rows.drop_duplicates(
    subset=["variant", "train_seed", "pca_solver", "oof_logloss"]
).sort_values(["pca_solver", "train_seed", "oof_logloss"])
all_rows.to_csv(ROOT / "results" / "preprocess_comparison.csv", index=False)

print("Merged rows:", len(all_rows))
print("\nBest randomized-SVD variants (seed 42):")
sub = all_rows[(all_rows.pca_solver == "randomized") & (all_rows.train_seed == 42)]
print(sub.head(15)[["variant", "n_features", "oof_logloss"]].to_string(index=False))

print("\nFull-SVD variants:")
sub = all_rows[all_rows.pca_solver == "full"]
print(sub[["variant", "n_features", "oof_logloss", "fold_losses"]].to_string(index=False))

print("\nMulti-seed summary (randomized SVD, plus non-PCA variants):")
multi = all_rows[
    (all_rows.pca_solver.isin(["randomized", "none"])) & (all_rows.train_seed.isin([42, 43, 44]))
]
pivot = multi.pivot_table(index="variant", columns="train_seed", values="oof_logloss", aggfunc="mean")
pivot["mean"] = pivot.mean(axis=1)
pivot = pivot.sort_values("mean")
print(pivot.round(6).to_string())
pivot.to_csv(ROOT / "results" / "preprocess_multiseed_summary.csv")

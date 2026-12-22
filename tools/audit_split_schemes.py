#!/usr/bin/env python3
"""Audit the B / D / D+ / E split package and explain how E is constructed.

Outputs:
    results/split_schemes_audit.json
    results/split_schemes_comparison.csv

All numbers are computed from the package CSVs and the scored targets.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "MoA_CV_v1_seed42(1)"
RES = ROOT / "results"
DOMINANT = ("proteasome_inhibitor", "nfkb_inhibitor", "hmgcr_inhibitor")


def main() -> int:
    labels = pd.read_csv(PKG / "labels.csv")["label"].tolist()
    scored = pd.read_csv(ROOT / "data" / "processed" / "trt_targets_scored.csv")
    assert np.array_equal(
        pd.read_csv(PKG / "folds_E.csv", usecols=["sig_id"])["sig_id"].to_numpy(),
        scored["sig_id"].to_numpy(),
    )
    y = scored[labels].to_numpy(np.float32)

    schemes = {}
    rows = []
    for name in ("B", "D", "Dplus", "E"):
        f = pd.read_csv(PKG / f"folds_{name}.csv", dtype={"sig_id": str, "drug_id": str})
        fold_sizes = f["outer_fold"].value_counts().sort_index().tolist()
        drugs_per_fold = f.groupby("outer_fold")["drug_id"].nunique().tolist()
        total_pos = [int(y[(f["outer_fold"] == k).to_numpy()].sum()) for k in range(5)]
        dom = {
            lab: [int(y[(f["outer_fold"] == k).to_numpy(), labels.index(lab)].sum()) for k in range(5)]
            for lab in DOMINANT
        }
        seen_fit, seen_pool = [], []
        overlap_fit_int, overlap_fit_out, overlap_int_out = [], [], []
        for k in range(5):
            role = f[f"round_{k}"]
            fit = role == "fit"
            inn = role == "internal_val"
            out = role == "outer_val"
            fit_drugs = set(f.loc[fit, "drug_id"])
            int_drugs = set(f.loc[inn, "drug_id"])
            out_drugs = set(f.loc[out, "drug_id"])
            seen_fit.append(round(100 * float(f.loc[out, "drug_id"].isin(fit_drugs).mean()), 1))
            seen_pool.append(
                round(100 * float(f.loc[out, "drug_id"].isin(fit_drugs | int_drugs).mean()), 1)
            )
            overlap_fit_int.append(len(fit_drugs & int_drugs))
            overlap_fit_out.append(len(fit_drugs & out_drugs))
            overlap_int_out.append(len(int_drugs & out_drugs))

        schemes[name] = {
            "fold_sizes": fold_sizes,
            "drugs_per_fold": drugs_per_fold,
            "total_pos_per_fold": total_pos,
            "dominant_pos_per_fold": dom,
            "seen_outer_pct_fit": seen_fit,
            "seen_outer_pct_trainpool": seen_pool,
            "fit_internal_overlap_drugs": overlap_fit_int,
            "fit_outer_overlap_drugs": overlap_fit_out,
            "internal_outer_overlap_drugs": overlap_int_out,
        }
        rows.append(
            {
                "scheme": name,
                "fold_sizes": json.dumps(fold_sizes),
                "drugs_per_fold": json.dumps(drugs_per_fold),
                "seen_fit_pct_min": min(seen_fit),
                "seen_fit_pct_max": max(seen_fit),
                "seen_pool_pct_min": min(seen_pool),
                "seen_pool_pct_max": max(seen_pool),
                "proteasome_per_fold": json.dumps(dom["proteasome_inhibitor"]),
                "nfkb_per_fold": json.dumps(dom["nfkb_inhibitor"]),
                "hmgcr_per_fold": json.dumps(dom["hmgcr_inhibitor"]),
            }
        )

    # ---- E construction details ----
    e = pd.read_csv(PKG / "folds_E.csv", dtype={"sig_id": str, "drug_id": str})
    size = e.groupby("drug_id").size()
    small = size[size <= 19].index
    large = size[size > 19].index

    small_per_fold = e[e["drug_id"].isin(small)].groupby("outer_fold")["drug_id"].nunique().tolist()
    small_records_per_fold = [
        int((e["drug_id"].isin(small) & (e["outer_fold"] == k)).sum()) for k in range(5)
    ]
    large_records_per_fold = [
        int((e["drug_id"].isin(large) & (e["outer_fold"] == k)).sum()) for k in range(5)
    ]
    large_details = []
    for d in large:
        sub = e[e["drug_id"] == d]
        large_details.append(
            {
                "drug_id": d,
                "n_records": int(len(sub)),
                "per_fold": sub["outer_fold"].value_counts().sort_index().to_dict(),
            }
        )
    large_roles = {}
    for k in range(5):
        roles = {}
        for d in large:
            sub = e[e["drug_id"] == d]
            vc = sub[f"round_{k}"].value_counts().to_dict()
            roles[d] = {str(key): int(val) for key, val in vc.items()}
        large_roles[f"round_{k}"] = roles

    internal_drugs_small = []
    for k in range(5):
        role = e[f"round_{k}"]
        inn = e[role == "internal_val"]
        fit = e[role == "fit"]
        out = e[role == "outer_val"]
        internal_drugs_small.append(
            {
                "round": k,
                "n_fit": int(len(fit)),
                "n_internal": int(len(inn)),
                "n_outer": int(len(out)),
                "n_drugs": int(inn["drug_id"].nunique()),
                "n_small_drugs": int(inn[inn["drug_id"].isin(small)]["drug_id"].nunique()),
                "n_large_drugs": int(inn[inn["drug_id"].isin(large)]["drug_id"].nunique()),
                "n_large_records": int(inn[inn["drug_id"].isin(large)].shape[0]),
                "large_drug_ids": sorted(inn[inn["drug_id"].isin(large)]["drug_id"].unique().tolist()),
            }
        )

    # small-drug internal round counts (0..4)
    mat = pd.DataFrame({k: e.groupby("drug_id")[f"round_{k}"].first() for k in range(5)}).loc[small]
    internal_rounds = mat.eq("internal_val").sum(axis=1).value_counts().sort_index().to_dict()

    e_details = {
        "threshold_records": 19,
        "n_drugs_total": int(len(size)),
        "n_small_drugs": int(len(small)),
        "n_large_drugs": int(len(large)),
        "small_records": int(size[small].sum()),
        "large_records": int(size[large].sum()),
        "small_records_pct": round(100 * float(size[small].sum() / len(e)), 1),
        "large_records_pct": round(100 * float(size[large].sum() / len(e)), 1),
        "small_drugs_per_fold": small_per_fold,
        "small_records_per_fold": small_records_per_fold,
        "large_records_per_fold": large_records_per_fold,
        "large_details": large_details,
        "large_roles": large_roles,
        "internal_by_round": internal_drugs_small,
        "small_internal_round_counts": {str(k): int(v) for k, v in internal_rounds.items()},
        "small_outer_pos_per_fold": [
            int(y[(e["drug_id"].isin(small) & (e["outer_fold"] == k)).to_numpy()].sum())
            for k in range(5)
        ],
        "large_outer_pos_pct": [
            round(
                100
                * float(
                    y[(e["drug_id"].isin(large) & (e["outer_fold"] == k)).to_numpy()].sum()
                    / max(y[(e["outer_fold"] == k).to_numpy()].sum(), 1)
                ),
                1,
            )
            for k in range(5)
        ],
    }

    # ---- same-drug leakage rates (record-level and positive-level) ----
    def leakage_stats(name: str) -> dict:
        f = pd.read_csv(PKG / f"folds_{name}.csv", dtype={"sig_id": str, "drug_id": str})
        rounds = []
        for k in range(5):
            role = f[f"round_{k}"]
            out = role == "outer_val"
            fit = role == "fit"
            pool = role != "outer_val"
            fit_drugs = set(f.loc[fit, "drug_id"])
            pool_drugs = set(f.loc[pool, "drug_id"])
            out_drugs = f.loc[out, "drug_id"]
            fit_seen = out_drugs.isin(fit_drugs).to_numpy()
            pool_seen = out_drugs.isin(pool_drugs).to_numpy()
            yo = y[out.to_numpy()]
            rounds.append(
                {
                    "round": k,
                    "outer_records": int(out.sum()),
                    "fit_seen_records": int(fit_seen.sum()),
                    "pool_seen_records": int(pool_seen.sum()),
                    "fit_seen_rec_pct": round(100 * float(fit_seen.mean()), 2),
                    "pool_seen_rec_pct": round(100 * float(pool_seen.mean()), 2),
                    "outer_pos": int(yo.sum()),
                    "fit_seen_pos": int(yo[fit_seen].sum()),
                    "pool_seen_pos": int(yo[pool_seen].sum()),
                    "fit_seen_pos_pct": round(
                        100 * float(yo[fit_seen].sum() / max(yo.sum(), 1)), 2
                    ),
                    "pool_seen_pos_pct": round(
                        100 * float(yo[pool_seen].sum() / max(yo.sum(), 1)), 2
                    ),
                    "outer_drugs": int(out_drugs.nunique()),
                    "fit_seen_drugs": int(len(set(out_drugs) & fit_drugs)),
                    "pool_seen_drugs": int(len(set(out_drugs) & pool_drugs)),
                }
            )
        df = pd.DataFrame(rounds)
        overall = {
            "outer_records": int(df.outer_records.sum()),
            "fit_seen_records": int(df.fit_seen_records.sum()),
            "pool_seen_records": int(df.pool_seen_records.sum()),
            "fit_seen_rec_pct": round(
                100 * float(df.fit_seen_records.sum() / df.outer_records.sum()), 2
            ),
            "pool_seen_rec_pct": round(
                100 * float(df.pool_seen_records.sum() / df.outer_records.sum()), 2
            ),
            "outer_pos": int(df.outer_pos.sum()),
            "fit_seen_pos": int(df.fit_seen_pos.sum()),
            "pool_seen_pos": int(df.pool_seen_pos.sum()),
            "fit_seen_pos_pct": round(
                100 * float(df.fit_seen_pos.sum() / df.outer_pos.sum()), 2
            ),
            "pool_seen_pos_pct": round(
                100 * float(df.pool_seen_pos.sum() / df.outer_pos.sum()), 2
            ),
        }
        return {"rounds": rounds, "overall": overall}

    leakage = {name: leakage_stats(name) for name in ("B", "D", "Dplus", "E")}

    # Per-label positive leakage for E.
    total_pos = np.zeros(len(labels))
    fit_pos = np.zeros(len(labels))
    pool_pos = np.zeros(len(labels))
    for k in range(5):
        role = e[f"round_{k}"]
        out = (role == "outer_val").to_numpy()
        fit = (role == "fit").to_numpy()
        pool = (role != "outer_val").to_numpy()
        fit_drugs = set(e.loc[fit, "drug_id"])
        pool_drugs = set(e.loc[pool, "drug_id"])
        out_drugs = e.loc[out, "drug_id"]
        fit_seen = out_drugs.isin(fit_drugs).to_numpy()
        pool_seen = out_drugs.isin(pool_drugs).to_numpy()
        yo = y[out]
        total_pos += yo.sum(0)
        fit_pos += yo[fit_seen].sum(0)
        pool_pos += yo[pool_seen].sum(0)
    e_label = pd.DataFrame(
        {
            "label": labels,
            "outer_pos": total_pos.astype(int),
            "fit_seen_pos": fit_pos.astype(int),
            "pool_seen_pos": pool_pos.astype(int),
        }
    )
    e_label["fit_seen_pos_pct"] = (
        100 * e_label["fit_seen_pos"] / e_label["outer_pos"].clip(lower=1)
    ).round(2)
    e_label["pool_seen_pos_pct"] = (
        100 * e_label["pool_seen_pos"] / e_label["outer_pos"].clip(lower=1)
    ).round(2)
    e_label = e_label.sort_values("pool_seen_pos_pct", ascending=False)
    e_label.to_csv(RES / "E_label_leakage.csv", index=False)

    audit = {
        "schemes": schemes,
        "E": e_details,
        "leakage": leakage,
        "E_label_leakage": {
            "n_labels_total": int(len(labels)),
            "n_labels_with_fit_seen_pos": int((e_label["fit_seen_pos"] > 0).sum()),
            "n_labels_with_pool_seen_pos": int((e_label["pool_seen_pos"] > 0).sum()),
            "top": e_label.head(20).to_dict(orient="records"),
        },
    }

    # D vs D+ and the original project split.
    d_df = pd.read_csv(PKG / "folds_D.csv", dtype={"sig_id": str, "drug_id": str})
    dp_df = pd.read_csv(PKG / "folds_Dplus.csv", dtype={"sig_id": str, "drug_id": str})
    ours_df = pd.read_csv(ROOT / "data" / "processed" / "folds_drug_group.csv", dtype={"sig_id": str, "drug_id": str})
    dmap = d_df.groupby("drug_id")["outer_fold"].first()
    dpmap = dp_df.groupby("drug_id")["outer_fold"].first()
    omap = ours_df.groupby("drug_id")["outer_fold"].first()
    dm = d_df[["sig_id", "outer_fold"]].merge(
        dp_df[["sig_id", "outer_fold"]], on="sig_id", suffixes=("_D", "_Dp")
    )
    audit["D_vs_Dplus"] = {
        "drug_agreement": round(float((dmap == dpmap).mean()), 3),
        "record_agreement": round(float((dm["outer_fold_D"] == dm["outer_fold_Dp"]).mean()), 3),
    }
    audit["original_drug_group_vs_package"] = {
        "vs_D_drug_agreement": round(float((omap == dmap).mean()), 3),
        "vs_Dplus_drug_agreement": round(float((omap == dpmap).mean()), 3),
    }
    RES.mkdir(exist_ok=True)
    (RES / "split_schemes_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(RES / "split_schemes_comparison.csv", index=False)
    print("saved", RES / "split_schemes_audit.json")
    print("saved", RES / "split_schemes_comparison.csv")
    print("saved", RES / "E_label_leakage.csv")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nleakage overall:")
    print(pd.DataFrame({k: v["overall"] for k, v in leakage.items()}).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

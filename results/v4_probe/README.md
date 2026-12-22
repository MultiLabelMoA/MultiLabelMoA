# v4 preprocessing probe (4+1 protocol)

Fast independent check of candidate feature sets before the full v4 cache is ready. Every transform is fitted on the 4 training folds (`outer_fold != k`) and reused for all models and variants; the held-out fold is used for both early stopping and scoring (same 4+1 protocol as `src/train_valtest_sweep.py`).

**Final scope:** `E`, models `mlp`, `proj_1dcnn`, `lr`, 7 core variants = 21 completed runs. `drug_group`, `res_mlp`, and the 3 optional variants (`raw_pca_nostd`, `rg`, `raw_pca_g100_c20`) were **not** run: GPU training was stopped at the lead's request to avoid duplicating the full v4 feature screen. `res_mlp` was aborted mid-fold 3 and has no saved run (`res_mlp` completed = 0).

- Seed: 42; smoothing: 0.001; optimizer: AdamW; config set: `final` (from `src/train_final_handoff.py`); PCA solver: `covariance_eigh`.
- Configs: `mlp` hidden=256/lr=1e-3/epochs=80/patience=10; `proj_1dcnn` 64x16/lr=1e-3/epochs=80/patience=10; `lr` lr=0.03/wd=0.01/epochs=150/patience=25; `res_mlp` hidden=1024/lr=5e-4/epochs=80/patience=10. Batch 512, plateau scheduler, wd=1e-4 unless noted, loss = `WeightedSmoothedBCE(smoothing=0.001)`.
- PCA: `svd_solver="covariance_eigh"` (exact covariance-eigendecomposition PCA, mathematically equivalent to full SVD with the same component signs). On 17.5k x 772 it is ~0.35 s vs ~5-40 s for `full`; standardized scores differ from `full` by ~1e-5 mean / ~1.6e-3 max. Use `--pca-solver full` for a bit-exact SVD run.
- OOF206 is the official column-wise log loss; OOF203 excludes dominant labels (`base.dominant_keep_mask`). Fold losses are recomputed from the saved OOF arrays and match the training-time values to <1e-7. Test predictions are the 5-fold mean with ctl_vehicle rows zeroed.


## Feature variants

| variant | dim | construction |
|---|---:|---|
| `std_pca_stats` | 953 | [g_std(772), c_std(100), cond(4), pca_g_std(50), pca_c_std(15), stats(12)] |
| `raw_pca` | 69 | [pca_g_raw(50), pca_c_raw(15), cond(4)] |
| `raw_pca_stats` | 81 | [pca_g_raw(50), pca_c_raw(15), stats(12), cond(4)] |
| `std_pca` | 69 | [pca_g_std(50), pca_c_std(15), cond(4)] |
| `rg_pca` | 69 | [pca_g_rg(50), pca_c_rg(15), cond(4)] |
| `raw` | 876 | [g_raw(772), c_raw(100), cond(4)] |
| `raw_pca256_stats` | 256 | [pca_g_raw(200), pca_c_raw(40), stats(12), cond(4)] |

`raw` = unscaled raw g/c; `std` = per-feature StandardScaler; `rg` = QuantileTransformer(output_distribution='normal', n_quantiles=1000, fit on fit rows); `stats` = 12 row stats (mean/std/min/max/skew/kurtosis of raw g and c) standardized on fit rows. PCA scores are standardized on fit rows unless the variant ends in `nostd`.

Optional variants implemented in `src/probe_v4.py` (`raw_pca_nostd` 69, `rg` 876, `raw_pca_g100_c20` 124) were not run in this pass.


## E: OOF206 (lower is better)

| variant | mlp | proj_1dcnn | lr |
|---|---|---|---|
| std_pca_stats | **0.017848** | 0.017961 | 0.021524 |
| raw_pca | 0.017894 | **0.017604** | **0.018623** |
| raw_pca_stats | 0.017884 | 0.017608 | 0.018666 |
| std_pca | 0.018065 | 0.017758 | 0.018777 |
| rg_pca | 0.018164 | 0.017849 | 0.018787 |
| raw | 0.017854 | 0.017964 | 0.030143 |
| raw_pca256_stats | 0.018336 | 0.017919 | 0.019885 |

### E: OOF203 (exclude dominant labels)

| variant | mlp | proj_1dcnn | lr |
|---|---|---|---|
| std_pca_stats | **0.017851** | 0.017940 | 0.021477 |
| raw_pca | 0.017884 | **0.017600** | **0.018597** |
| raw_pca_stats | 0.017884 | 0.017608 | 0.018651 |
| std_pca | 0.018039 | 0.017738 | 0.018732 |
| rg_pca | 0.018145 | 0.017825 | 0.018750 |
| raw | 0.017859 | 0.017945 | 0.030117 |
| raw_pca256_stats | 0.018331 | 0.017915 | 0.019884 |

### E: Δ206 vs `std_pca_stats` baseline (same model; negative = better)

| variant | mlp | proj_1dcnn | lr |
|---|---|---|---|
| std_pca_stats | +0.000000 | +0.000000 | +0.000000 |
| raw_pca | +0.000046 | -0.000357 | -0.002901 |
| raw_pca_stats | +0.000036 | -0.000352 | -0.002858 |
| std_pca | +0.000217 | -0.000202 | -0.002746 |
| rg_pca | +0.000316 | -0.000112 | -0.002737 |
| raw | +0.000006 | +0.000003 | +0.008620 |
| raw_pca256_stats | +0.000488 | -0.000042 | -0.001639 |

### E: fold mean ± std (recomputed from OOF) and runtime

| model | variant | fold mean ± std | OOF206 | train s | infer s |
|---|---|---|---:|---:|---:|
| mlp | `std_pca_stats` | 0.017847 ± 0.000349 | 0.017848 | 47.7 | 0.1 |
| mlp | `raw` | 0.017852 ± 0.000340 | 0.017854 | 58.2 | 0.1 |
| mlp | `raw_pca_stats` | 0.017883 ± 0.000313 | 0.017884 | 81.7 | 0.1 |
| proj_1dcnn | `raw_pca` | 0.017602 ± 0.000294 | 0.017604 | 94.6 | 0.2 |
| proj_1dcnn | `raw_pca_stats` | 0.017607 ± 0.000311 | 0.017608 | 96.9 | 0.2 |
| proj_1dcnn | `std_pca` | 0.017757 ± 0.000280 | 0.017758 | 83.5 | 0.2 |
| lr | `raw_pca` | 0.018621 ± 0.000441 | 0.018623 | 94.3 | 0.1 |
| lr | `raw_pca_stats` | 0.018663 ± 0.000432 | 0.018666 | 101.9 | 0.1 |
| lr | `std_pca` | 0.018776 ± 0.000458 | 0.018777 | 79.0 | 0.0 |

## Baseline check: `std_pca_stats` vs known 4+1 AdamW numbers

Known numbers come from the cached 953d features (`results/final_E/adamw/summary.csv`, `results/final_4plus1/adamw/summary.csv`; full-SVD PCA, cached features). Differences are expected to be tiny and come from the PCA solver only.

| split | model | known 206 | probe 206 | Δ206 | known 203 | probe 203 | Δ203 |
|---|---|---:|---:|---:|---:|---:|---:|
| E | mlp | 0.017847 | 0.017848 | +0.000001 | 0.017848 | 0.017851 | +0.000003 |
| E | proj_1dcnn | 0.017968 | 0.017961 | -0.000008 | 0.017948 | 0.017940 | -0.000008 |
| E | lr | 0.021496 | 0.021524 | +0.000028 | 0.021450 | 0.021477 | +0.000027 |

## Observations (auto-generated)

**E**
- mlp: best `std_pca_stats` = 0.017848 (+0.000000 vs baseline); baseline = 0.017848
- proj_1dcnn: best `raw_pca` = 0.017604 (-0.000357 vs baseline); baseline = 0.017961
- lr: best `raw_pca` = 0.018623 (-0.002901 vs baseline); baseline = 0.021524
- mean Δ206 vs baseline across models (negative = better): `raw_pca` -0.001071, `raw_pca_stats` -0.001058, `std_pca` -0.000911, `rg_pca` -0.000844, `raw_pca256_stats` -0.000398, `std_pca_stats` +0.000000, `raw` +0.002876; non-baseline variants beat baseline in 10/18 (split, model) pairs.

### Conclusions (manual)

- **raw-PCA-only is model-dependent, not universal.** It clearly wins for `proj_1dcnn` (0.017961 → 0.017604, Δ = −3.57e-4, better on all 5 folds) and `lr` (0.021524 → 0.018623, Δ = −2.90e-3, better on all 5 folds). For `mlp` the 953d `std_pca_stats` baseline stays best: `raw_pca` is +4.6e-5 (worse on 4/5 folds); `raw` 876 is statistically tied (+5.5e-6, better on 3/5 folds) but offers no reason to switch.
- **Adding the 12 raw row stats to raw PCA is neutral.** `raw_pca_stats` vs `raw_pca`: −1.0e-5 mlp, +4.8e-6 proj, +4.3e-5 lr — the extra 12 dims do not buy anything here.
- **Standardizing before PCA (`std_pca`) or rank-gauss before PCA (`rg_pca`) is consistently worse than raw PCA** for all three models. Among the 69d PCA variants the order is `raw_pca` ≈ `raw_pca_stats` < `std_pca` < `rg_pca` (lower is better).
- **200/40 components (`raw_pca256_stats`) are too many:** +4.9e-4 vs baseline for mlp; for lr it is −1.64e-3 vs baseline (still a gain, but +1.26e-3 worse than `raw_pca`); and only −4.2e-5 for proj (vs −3.57e-4 for 50/15). The 50/15 plateau from `PREPROCESSING.md` holds under 4+1 E.
- **`raw` 876 (unscaled)** is tied with baseline for mlp/proj (+5.5e-6/+2.9e-6) but catastrophic for `lr` (0.0301) because `lr=0.03` is too large for unscaled features.
- **Suggested v4 direction (to confirm on drug_group and res_mlp):** keep `std_pca_stats` (953d) for MLP-type models; try `raw_pca` (69d) — optionally `raw_pca_stats` (81d) — for `proj_1dcnn` and linear baselines. The `proj_1dcnn` gain (−3.6e-4) is ~1.1× the fold std (~3.1e-4) and consistent across all 5 folds, so it is worth a multi-seed check; the `mlp` result argues against replacing 953d globally.

## Cross-check of v4 feature caches (CPU-only)

- `results/v4/features_E/std_pca_stats/round_{k}.npz` vs old `results/features_E/round_{k}_{trt,test}.npz` concatenated as `[g,c,cond,pca_g,pca_c,stats]`: **max abs diff = 0.000e+00** for every k=0..4, for both `X` (21948×953) and `X_test` (3982×953); `sig_id`, `test_sig_id`, `is_trt` identical. The v4 E cache is bit-exact with the old full-SVD cache; its per-fold transformer `fit_mask` also equals `outer_fold != k` (n_fit = 17548/17615/17594/17524/17511).
- `results/v4/features_drug_group/std_pca_stats`: `X` (21948×953) and `X_test` (3982×953), float32, all finite; `sig_id` order = `folds_drug_group.csv` = targets; `test_sig_id` = sample_submission order; `is_trt` = 3624 true / 358 ctl; per-fold transformer `fit_mask` equals `outer_fold != k` (n_fit = 17559/17558/17558/17559/17558). Fit-row means of the standardized columns are ≤1.3e-7 with std = 1.000000, while val-row means differ (0.12–1.24), confirming fit-only transforms.
- Note: the probe itself used `covariance_eigh`; the v4 E cache used full SVD. The probe's `std_pca_stats` baseline matches the cached-feature numbers to +1e-6 (mlp), −8e-6 (proj), +2.8e-5 (lr), so the solver difference is negligible for the variant ranking above.

## Caveats
- Scope: only `E`, only `mlp`/`proj_1dcnn`/`lr`, single training seed 42, 7 core variants. `drug_group`, `res_mlp`, and the optional variants are not covered; the `proj_1dcnn` raw-PCA gain is consistent across 5 folds but still needs a multi-seed / drug_group confirmation. The 4+1 protocol is optimistic because early stopping sees the scoring fold.
- `covariance_eigh` vs `full` PCA shifts the baseline by ≤2.8e-5 (probe vs cached-feature numbers); all variants use the same solver, so the comparison is internally consistent. The v4 E cache itself is bit-exact with the old full-SVD cache (see cross-check).
- Runtime excludes the shared per-fold preprocessing (reported in `E/preprocess_metrics.csv`; 5 folds took ~2 min under CPU contention). Per-run seconds are train+inference only and were inflated by shared-GPU/CPU contention with the v4 build/screen.
- Row stats are computed on raw g/c and standardized on fit rows, matching the existing 953d pipeline. Feature order for stats variants is `[pca_g, pca_c, stats, cond]`; order is irrelevant for these models (all are permutation-equivariant in input columns).
- `E/res_mlp` was aborted mid-fold 3 after the lead's stop request; it has no `metrics.json`/`oof.npy` and is excluded from `summary.csv` (0 completed res_mlp runs).


## Files
- `summary.csv`: 21 completed runs (E × 7 variants × 3 models), with OOF metrics, fold mean/std, deltas vs baseline, runtimes.
- `pivot_206_E.csv`, `pivot_203_E.csv`, `delta_206_E.csv`: wide tables.
- `E/{variant}/{model}/`: `oof.npy` (21948×206), `test_mean.npy` (3982×206), `fold_metrics.csv`, `metrics.json`.
- `E/preprocess_metrics.csv`, `E/oof_sig_id.npy`, `E/test_sig_id.npy`, `E/test_is_trt.npy`.
- `probe.log`: full progress log (including the aborted res_mlp attempt); `console_E_core.log` = stdout of the completed E core run; `console_E_resmlp.log` = aborted res_mlp run (no metrics written).


## Reproduce
```powershell
# completed run: E, 3 models, 7 core variants (21 runs)
.\.venv\Scripts\python.exe src\probe_v4.py --splits E --models mlp,proj_1dcnn,lr --variants core --out-dir results/v4_probe

# optional extensions (not run in this pass; completed runs are skipped on resume)
#   --variants all      adds raw_pca_nostd (69), rg (876), raw_pca_g100_c20 (124)
#   --models mlp,proj_1dcnn,lr,res_mlp
#   --splits drug_group
.\.venv\Scripts\python.exe src\probe_v4.py --splits E --models mlp,proj_1dcnn,lr,res_mlp --variants all --out-dir results/v4_probe
.\.venv\Scripts\python.exe src\probe_v4.py --summary-only --out-dir results/v4_probe
```

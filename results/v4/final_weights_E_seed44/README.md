# v4 final E-split weights (seed 44)

**E split only**: 7 models x 5 folds = **35** checkpoints (seed 44). Protocol is **4+1** (fit = 4 folds, val+test = the held-out fold; early stopping and scoring on that fold).

These checkpoints were regenerated with `src/train_v4.py` from `results/v4/configs/final_E_seed44.json` (`seed=44`, `save_checkpoints=true`, `tag=final` so run ids match the original runs in `results/v4/runs/`).
Verification (also recorded in `manifest.json`):

- rebuilt OOF predictions match the original seed run element-wise (max abs diff 0);
- rebuilt test predictions (`test_mean.npy`) match the original run element-wise (max abs diff 0);
- loading each fold checkpoint and predicting `outer_fold == k` reproduces the fold val loss in `fold_metrics.csv` (max abs diff < 1e-6);
- run OOF log loss equals the per-seed value in `summary_14.csv` `seed_oof206`.

## Layout

```
results/v4/final_weights_E_seed44/
  manifest.json              # run_id, config, metrics, sha256, verification
  E/<model>/
    fold_{0..4}_best.pt      # torch checkpoint (state_dict + configs)
    config.json / metrics.json / fold_metrics.csv / label_metrics.csv
```

## Loading

`tools/load_v4_model.py` rebuilds the model from the checkpoint config, loads the fold's fit-only feature cache
and returns test probabilities (ctl rows zeroed). In this branch its default `--weights-root` is
`results/v4/final_weights_E_seed44` (seed 42 lives in `results/v4/final_weights/`):

```powershell
.\venv\Scripts\python.exe tools\load_v4_model.py --split E --model mlp --fold 0 --check
.\venv\Scripts\python.exe tools\load_v4_model.py --split E --model mlp --fold 0 --out preds_E_mlp_fold0.npy
```

> Feature caches (`results/v4/features_E`, several GB) are not stored in this branch; rebuild them with
> `python src/build_features_v4.py --splits drug_group,E --specs all` and `python tools/build_extra_nostd_specs.py`.

## Mapping to results

| model | OOF206 (3-seed avg) | OOF203 (3-seed avg) | seed-44 checkpoint OOF206 |
|---|---:|---:|---:|
| lr | 0.018361 | 0.018287 | 0.018486 |
| mlp | 0.017390 | 0.017402 | 0.017511 |
| res_mlp | 0.017651 | 0.017657 | 0.017907 |
| proj_1dcnn | 0.017398 | 0.017404 | 0.017517 |
| direct_1dcnn | 0.018224 | 0.018127 | 0.018395 |
| clustered_branch_1dcnn | 0.017705 | 0.017681 | 0.017848 |
| deepinsight_2dcnn | 0.017663 | 0.017646 | 0.017750 |

> The last column is this seed's own run OOF; the canonical result is the 3-seed average.

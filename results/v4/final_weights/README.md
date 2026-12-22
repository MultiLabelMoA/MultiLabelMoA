# v4 final weights (seed 42)

This directory contains the **seed-42** 5-fold checkpoints for the 14 v4 final configurations.
The canonical 14 results in `results/v4/final/summary_14.csv` are **3-seed averages** (seeds 42/43/44).
Seeds 43/44 weights are not included; they can be regenerated with `results/v4/configs/final_*.json` + `save_checkpoints=true`.

## Layout

```
results/v4/final_weights/
  manifest.json                 # run_id, config, metrics, sha256 of every checkpoint
  <split>/<model>/
    fold_{0..4}_best.pt         # torch checkpoint (state_dict + configs)
    config.json / metrics.json  # seed-42 run metadata
```

## Loading

Each `.pt` is a dict with: `model`, `split`, `feature`, `optimizer`, `round`, `seed`,
`state_dict`, `model_config`, `train_config`, `muon`, `smoothing`, `ema_decay`, `aux`, `best_epoch`, `best_kind`.
`state_dict` is the best validation state (raw or EMA); it includes buffers such as `g_order`/`c_order`
(clustered) or `pixel_agg` (deepinsight).

A ready-to-use loader is `tools/load_v4_model.py`; it rebuilds the model from the checkpoint config,
loads the fold's fit-only feature cache and returns test probabilities (ctl rows zeroed).

```powershell
.\venv\Scripts\python.exe tools\load_v4_model.py --split E --model mlp --fold 0 --out preds_E_mlp_fold0.npy
```

## Mapping to results

| split | model | OOF206 (3-seed avg) | OOF203 | seed-42 checkpoint OOF206 |
|---|---|---:|---:|---:|
| E | clustered_branch_1dcnn | 0.017780 | 0.017755 | 0.017780 |
| E | deepinsight_2dcnn | 0.017747 | 0.017727 | 0.017747 |
| E | direct_1dcnn | 0.018390 | 0.018268 | 0.018390 |
| E | lr | 0.018484 | 0.018412 | 0.018484 |
| E | mlp | 0.017474 | 0.017481 | 0.017474 |
| E | proj_1dcnn | 0.017520 | 0.017522 | 0.017520 |
| E | res_mlp | 0.017870 | 0.017876 | 0.017870 |
| drug_group | clustered_branch_1dcnn | 0.020185 | 0.019014 | 0.020185 |
| drug_group | deepinsight_2dcnn | 0.020026 | 0.019025 | 0.020026 |
| drug_group | direct_1dcnn | 0.020889 | 0.019539 | 0.020889 |
| drug_group | lr | 0.020392 | 0.019605 | 0.020392 |
| drug_group | mlp | 0.019690 | 0.018795 | 0.019690 |
| drug_group | proj_1dcnn | 0.019572 | 0.018575 | 0.019572 |
| drug_group | res_mlp | 0.019920 | 0.019064 | 0.019920 |

> The last column is the seed-42 run's own OOF, for reference; the canonical result is the 3-seed average.
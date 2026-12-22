# v4 final: 7 models × 2 splits (4+1)

| split | model | feature | opt | seeds | OOF206 | OOF203 | clip | baseline | Δ |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| E | mlp | raw_pca_nostd | adamw | 42,43,44 | 0.017390 | 0.017402 | 0.0001 | 0.017847 | -0.000457 |
| E | proj_1dcnn | raw_pca_nostd | adamw | 42,43,44 | 0.017398 | 0.017404 | 0.0002 | 0.017942 | -0.000544 |
| E | res_mlp | raw_stats | adamw | 42,43,44 | 0.017651 | 0.017657 | 0 | 0.017998 | -0.000347 |
| E | deepinsight_2dcnn | cnn_raw_pca_stats | adamw | 42,43,44 | 0.017663 | 0.017646 | 0.0002 | 0.017874 | -0.000211 |
| E | clustered_branch_1dcnn | cnn_raw_pca_stats | adamw | 42,43,44 | 0.017705 | 0.017681 | 0.0001 | 0.017961 | -0.000256 |
| E | direct_1dcnn | raw_pca_g30_c10 | adamw | 42,43,44 | 0.018224 | 0.018127 | 0.0001 | 0.019121 | -0.000897 |
| E | lr | raw_pca_g30_c10 | adamw | 42,43,44 | 0.018361 | 0.018287 | 0.0007 | 0.021496 | -0.003135 |
| drug_group | proj_1dcnn | raw_pca_stats | adamw | 42,43,44 | 0.019437 | 0.018353 | 0.0005 | 0.020391 | -0.000954 |
| drug_group | mlp | raw_pca_nostd | adamw | 42,43,44 | 0.019556 | 0.018679 | 0.0005 | 0.020506 | -0.000950 |
| drug_group | res_mlp | raw_stats_extra | adamw | 42,43,44 | 0.019701 | 0.018735 | 0 | 0.020097 | -0.000396 |
| drug_group | deepinsight_2dcnn | cnn_rg_pca_stats | adamw | 42,43,44 | 0.019900 | 0.018877 | 0.0003 | 0.020099 | -0.000199 |
| drug_group | clustered_branch_1dcnn | cnn_rg_pca_stats | adamw | 42,43,44 | 0.020120 | 0.018834 | 0.0003 | 0.020287 | -0.000167 |
| drug_group | lr | raw_pca | adamw | 42,43,44 | 0.020152 | 0.019388 | 0.0007 | 0.023559 | -0.003407 |
| drug_group | direct_1dcnn | raw_pca_g30_c10 | muon | 42,43,44 | 0.020589 | 0.019171 | 0.0005 | 0.021367 | -0.000778 |

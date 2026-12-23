# 版本分支总览

> 生成时间：2026-12-22。每个分支只包含该版本的代码快照、配置、权重、结果与 `README.md`，不包含其他版本，也不依赖原仓库历史。
> 当前工作分支 `final_handoff` 仅新增本索引与构建/推送脚本（`tools/build_version_branches.py`、`tools/push_chunked.py`），原有模型/结果未改动；以下 16 个分支均已 push 到 `origin`（含 2026-12-23 新增的 5 个 seed 权重分支）。
> v0/v1/v4–v9/lightgbm 为 orphan 独立根提交；v2/v3 因单次 push 体积过大，采用“分块临时分支 + 合并提交”推送，最终树内容与本地一致，临时分支已删除。

| 分支 | 提交 | 基于 | 内容 | 权重 `.pt` | README |
|---|---|---|---:|---:|---|
| `v0-initial-7models` | `4051f33` | `8b414f5` | 初始 7 模型 × 3 划分（3 折角色，876 维） | 105 | `git show v0-initial-7models:README.md` |
| `v1-hpo` | `bdebdf9` | `8b414f5` | HPO 调参（7 模型，drug_group；D+/E 验证） | 0 | `git show v1-hpo:README.md` |
| `v2-aux-multitask` | `c5a0f8e` | `99174ef` | 辅助标签多任务（608 输出，3 种子，3 划分） | 315 | `git show v2-aux-multitask:README.md` |
| `v3-muon` | `1c79811` | `5b1e838` | Muon 优化器（3 折角色 + 4+1，7 模型 × 3 划分） | 485 | `git show v3-muon:README.md` |
| `v4-valtest` | `5af61b4` | `5b1e838` | 4+1 协议（AdamW，7 模型 × 3 划分） | 105 | `git show v4-valtest:README.md` |
| `v5-loss-fusion` | `dd40421` | `99174ef` | 损失函数 / 折加权 / 辅助融合 | 15 | `git show v5-loss-fusion:README.md` |
| `v6-handoff-dg-953` | `d493ed1` | `a9b49ad` | Final handoff v1（drug_group 3 折角色，953 维 + 0.001） | 65 | `git show v6-handoff-dg-953:README.md` |
| `v7-handoff-4plus1-dg` | `433d521` | `1bd2a18` | Final handoff v2（4+1 + drug_group，953 维，AdamW/Muon 候选） | 70 | `git show v7-handoff-4plus1-dg:README.md` |
| `v8-handoff-4plus1-e` | `1783c45` | `eae94d9` | Final handoff v3（4+1 + E，953 维；当前 handoff） | 105 | `git show v8-handoff-4plus1-e:README.md` |
| `v9-v4-final` | `4c91115` | `eae94d9` | v4 新特征 + 新配方（4+1，7 模型 × 2 划分，3 种子） | 70 | `git show v9-v4-final:README.md` |
| `v9-v4-seed43-e` | `9aa4875` | `4c91115` | v9 + **E 划分 seed 43** 权重（7 模型 × 5 折，4+1） | 35（新增）+ 70（seed 42） | `git show v9-v4-seed43-e:README.md` |
| `v9-v4-seed44-e` | `4e0d85a` | `4c91115` | v9 + **E 划分 seed 44** 权重（7 模型 × 5 折，4+1） | 35（新增）+ 70（seed 42） | `git show v9-v4-seed44-e:README.md` |
| `v9-v4-seed43-44-e` | `d942f9d` | `4c91115` | v9 + **E 划分 seed 43–46** 权重合并分支（7 模型 × 5 折 × 4 种子，4+1；后续追加 seed 45/46） | 140（新增）+ 70（seed 42） | `git show v9-v4-seed43-44-e:README.md` |
| `v2-aux-seed43` | `56a0077` | `c5a0f8e` | v2 辅助多任务 **seed 43** 单种子快照（7 模型 × 3 划分 × 5 折） | 105 | `git show v2-aux-seed43:README.md` |
| `v2-aux-seed44` | `40dc9be` | `c5a0f8e` | v2 辅助多任务 **seed 44** 单种子快照（7 模型 × 3 划分 × 5 折） | 105 | `git show v2-aux-seed44:README.md` |
| `lightgbm-handoff` | `deb74d7` | `eae94d9` | LightGBM 队友交付（drug_group，888 维） | 0 | `git show lightgbm-handoff:README.md` |

## 使用

```powershell
# 查看所有版本分支
git branch --list 'v*' 'lightgbm*'

# 切到某个版本（建议用独立 worktree，避免影响当前工作区）
git worktree add ..\MoA-v9 v9-v4-final
# 或者直接切换（当前工作区有未提交的 v4 文件，请先 stash/commit）
git switch v9-v4-final
```

每个分支根目录的 `README.md` 写明：

- **这个分支做什么**；
- **代码路径**（`src/`、`tools/` 下对应脚本）；
- **配置路径**（`results/...` 下 `config.json` / `selected_best_config.json` / `manifest.json`）；
- **权重路径**（`.pt` 目录、数量、命名、是否 seed 42 / 多候选）；
- **结果**（OOF206/203 表、汇总 CSV/JSON 路径）；
- **复现命令**与口径注意。

## 重要说明

- **v1 HPO、v5 的 loss/fold weighting、LightGBM** 没有保存 `.pt` 权重；README 已注明，可按配置/脚本重训。
- **v3** 含 `muon_sweep` 210 个正式权重 + `muon_pilot` 275 个探索权重；**v6** 含 35 个主权重 + 30 个 baseline check 权重；**v8** 含 `final_E` 70 个候选 + `handoff/base_models` 35 个选中权重（重复候选）。
- **v9** 的 70 个权重是 **seed 42**；14 个最终结果是 seeds 42/43/44 的 3 种子平均；E 划分的 seed 43/44 权重见 `v9-v4-seed43-e` / `v9-v4-seed44-e`（各 35 个，按原配置重训，OOF/测试预测与原 seed run 逐元素一致）；drug_group 的 seed 43/44 权重仍可用 `results/v4/configs/final_*.json` + `save_checkpoints=true` 重训。
- **v9-v4-seed43-44-e** 是 E 划分 seed 43/44/45/46 的合并分支（分支名沿用最初创建时的 seed43-44）；其中 seed 43/44 由原 3 种子 run 重训（与 `results/v4/runs/` 原 run 逐元素一致），seed 45/46 为追加的新种子；每个 seed 目录下 `manifest.json` 记录 OOF、sha256 与重建校验。
- **v2-aux-seed43 / v2-aux-seed44** 是 `v2-aux-multitask` 的单种子快照：各保留 105 个 seed 43 / seed 44 权重，其他种子权重目录已移除；跨种子汇总 CSV 保留作对照。
- 为控制分支体积，分支内**不包含** `*.npy`（OOF/test 预测）、特征缓存、原始 `lish-moa/` 数据；保留 summary/metrics/weights/config 与复现脚本。
- 分支总量约 **5.7 GB**（git pack）；已全部 push 到 `origin`。v2/v3 因单次 push 体积过大，采用分块临时分支 + 合并提交推送；临时分支已删除，最终分支树与本地一致。

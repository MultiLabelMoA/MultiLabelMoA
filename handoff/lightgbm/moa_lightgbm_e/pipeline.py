"""从官方 CSV 生成 E 分折，训练 V2.2a 并评估和推断 V2.3。"""
import math
from pathlib import Path
import subprocess

import joblib
import numpy as np
import pandas as pd

from .common import digest, read_frozen, read_json, write_json
from .feature_pipeline import FEATURE_COLUMNS, fit_transform, transform
from .metrics import evaluate
from .splits import CONDITIONS, MAP, METHOD, hybrid_folds, make_roles, read_base, require, seed_for

MODULE_DIR = Path(__file__).resolve().parents[1]
ROUNDS = tuple(range(5))
VERSIONS = ('v22a', 'v23', 'prior')
TRAIN_INPUTS = ('train_features.csv', 'train_drug.csv', 'train_targets_scored.csv')


def generate_split(base, seed):
    fold = hybrid_folds(base, seed)
    frame = base.records[['drug_id', 'cp_time', 'cp_dose']].copy()
    frame['outer_fold'] = fold - 1
    for r in ROUNDS:
        frame[f'round_{r}'] = make_roles(base, fold, r + 1, method=METHOD, seed=seed_for(seed, r + 1)).map(MAP)
    roles = frame[[f'round_{r}' for r in ROUNDS]]
    require(roles.isin(MAP.values()).all().all() and roles.eq('outer_val').sum(axis=1).eq(1).all(), '外验覆盖异常')
    return frame.rename_axis('sig_id')


def train_inputs(data_dir):
    config = read_json(MODULE_DIR / 'config/v22a.json')
    base = read_base(data_dir)
    require(base.labels.shape == (21948, 206) and list(base.labels) == config['Labels'], '官方训练样本规模或标签列序异常')
    return config, base


def feature_input(path):
    frame = pd.read_csv(path, dtype={'sig_id': str}).set_index('sig_id', verify_integrity=True)
    require(not frame.index.hasnans and (frame.index.str.strip() != '').all(), '样本编号缺失')
    require(frame.cp_type.isin(CONDITIONS['cp_type']).all(), '未知处理类型')
    return frame


def split_output(data_dir, path, seed):
    _, base = train_inputs(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        generate_split(base, seed).to_csv(stream, lineterminator='\n')


def prepare_round(folder, r, frame, base, raw):
    role = frame[f'round_{r}']
    fit = frame.index[role.eq('fit')]
    inner = frame.index[role.eq('internal_val')]
    drugs = frame.drug_id
    require(set(drugs.loc[fit]).isdisjoint(drugs.loc[inner]), '拟合和内验同药')
    fit_y, inner_y = base.labels.loc[fit], base.labels.loc[inner]
    n = fit_y.sum().to_numpy()
    d = fit_y.groupby(drugs.loc[fit]).max().sum().to_numpy()
    inner_pos = inner_y.sum().to_numpy()
    single = (n == 0) | (n == len(fit))
    groups = np.select([single, (n < 30) | (d == 1), (n < 100) | (d < 5)], ['G0', 'G1', 'G2'], default='G3')
    tasks = []
    for j, label in enumerate(base.labels):
        tasks.append(dict(Label=label, Group=str(groups[j]), Fit_Pos=int(n[j]), Fit_Pos_Drugs=int(d[j]),
                          Inner_Pos=int(inner_pos[j]), Prior=float((n[j] + .5) / (len(fit) + 1))))
    fit_x, transformer = fit_transform(raw.loc[fit])
    inner_x = transform(raw.loc[inner], transformer)
    joblib.dump(transformer, folder / 'cell_pca_pipeline.joblib', compress=3)
    np.savez(folder / 'train.npz', fit_X=fit_x.to_numpy(dtype=float), fit_y=fit_y.to_numpy(),
             internal_val_X=inner_x.to_numpy(dtype=float), internal_val_y=inner_y.to_numpy())
    write_json(folder / 'support.json', dict(Round=r, Fit_N=len(fit), Inner_N=len(inner),
               Features=list(fit_x), Transformer_SHA256=digest(folder / 'cell_pca_pipeline.joblib'), Tasks=tasks))


def apply_iteration_rule(round_item):
    tasks = round_item['Tasks']
    reference = [task['Best'] for task in tasks if task['Group'] == 'G1'
                 and 0 < task['Inner_Pos'] < round_item['Inner_N'] and task['Best'] > 0]
    require(reference, f"第 {round_item['Round']} 轮没有合法的 G1 内验双类参考任务")
    quantiles = np.quantile(reference, [.25, .50, .75, .90], method='linear')
    cap = max(1, math.ceil(quantiles[2]))
    round_item.update(K=cap, Reference_Tasks=len(reference), Best_Min=min(reference), Best_Max=max(reference),
                      Best_P25=float(quantiles[0]), Best_Median=float(quantiles[1]),
                      Best_P75=float(quantiles[2]), Best_P90=float(quantiles[3]))
    for task in tasks:
        task['Eligible'] = task['Group'] == 'G1' and task['Inner_Pos'] == 0 and task['Best'] > 0
        task['V23'] = min(task['Best'], cap) if task['Eligible'] else task['Best']
    return round_item


def worker(executable, action, run_dir, r):
    subprocess.run([executable, '-B', '-m', 'moa_lightgbm_e.model_worker', action, str(run_dir), str(r)],
                   cwd=MODULE_DIR, check=True)


def train(data_dir, run_dir, seed, executable):
    config, base = train_inputs(data_dir)
    raw = feature_input(data_dir / 'train_features.csv')
    frame = generate_split(base, seed)
    environment = subprocess.check_output([executable, '-c', 'import lightgbm; print(lightgbm.__version__)'], text=True).strip()
    input_digests = {name: digest(data_dir / name) for name in TRAIN_INPUTS}
    run_dir.mkdir(parents=True)
    write_json(run_dir / 'training_config.json', config)
    frame.to_csv(run_dir / 'folds_E.csv', encoding='utf-8-sig', lineterminator='\n')
    trained = []
    for r in ROUNDS:
        folder = run_dir / f'round_{r}'
        folder.mkdir()
        prepare_round(folder, r, frame, base, raw)
        worker(executable, 'train', run_dir, r)
        trained.append(apply_iteration_rule(read_json(folder / 'trained.json')))
    plan = run_dir / 'frozen_iteration_config.json'
    write_json(plan, dict(Version='E-V2.3', Seed=seed, LightGBM=environment, Threads=config['Params']['num_threads'],
                         Labels=config['Labels'], Fold_SHA256=digest(run_dir / 'folds_E.csv'), Inputs=input_digests,
                         Training_Config_SHA256=digest(run_dir / 'training_config.json'), Rounds=trained))
    plan.with_suffix('.sha256').write_text(digest(plan) + '\n', encoding='ascii')
    fields = ('Round', 'K', 'Reference_Tasks', 'Best_Min', 'Best_P25', 'Best_Median', 'Best_P75', 'Best_P90', 'Best_Max')
    pd.DataFrame([{key: item[key] for key in fields} for item in trained]).to_csv(run_dir / 'iteration_cap_by_round.csv', index=False)


def feature_matrix(raw, folder, item):
    path = folder / 'cell_pca_pipeline.joblib'
    require(digest(path) == item['Transformer_SHA256'], 'PCA 转换器摘要不符')
    matrix = transform(raw, joblib.load(path))
    require(list(matrix) == item['Features'] == list(FEATURE_COLUMNS), '特征列序不符')
    return matrix.to_numpy(dtype=float)


def outer_evaluation(data_dir, run_dir, executable):
    frozen = read_frozen(run_dir)
    require(all(digest(data_dir / name) == expected for name, expected in frozen['Inputs'].items()), '训练输入摘要不符')
    split = run_dir / 'folds_E.csv'
    require(digest(split) == frozen['Fold_SHA256'], '分折摘要不符')
    _, base = train_inputs(data_dir)
    raw = feature_input(data_dir / 'train_features.csv')
    frame = pd.read_csv(split, dtype={'sig_id': str}).set_index('sig_id', verify_integrity=True)
    require(frame.index.equals(base.labels.index) and list(base.labels) == frozen['Labels'], '分折或标签顺序不符')
    cases, grouped = [], []
    oof = {version: pd.DataFrame(index=frame.index, columns=base.labels.columns, dtype=float) for version in VERSIONS}
    all_unseen = pd.Series(False, index=frame.index)
    predictions = run_dir / 'predictions'
    predictions.mkdir(exist_ok=True)
    for r, item in enumerate(frozen['Rounds']):
        folder = run_dir / f'round_{r}'
        role = frame[f'round_{r}']
        ids = frame.index[role.eq('outer_val')]
        unseen = ~frame.drug_id.loc[ids].isin(frame.drug_id.loc[role.ne('outer_val')])
        all_unseen.loc[ids] = unseen
        y, drugs = base.labels.loc[ids], frame.drug_id.loc[ids]
        np.save(folder / 'outer_X.npy', feature_matrix(raw.loc[ids], folder, item), allow_pickle=False)
        worker(executable, 'outer', run_dir, r)
        with np.load(folder / 'outer_predictions.npz', allow_pickle=False) as data:
            prior = data['prior']
            edited = [task['V23'] != task['Best'] for task in item['Tasks']]
            unchanged = np.logical_not(edited)
            require(np.array_equal(data['v22a'][:, unchanged], data['v23'][:, unchanged]), '未调整任务的预测变化')
            for version in VERSIONS:
                p = data[version]
                oof[version].loc[ids] = p
                case, per, *_ = evaluate(y, p, prior, drugs)
                cases.append(dict(Round=r, Version=version, **case))
                per.insert(0, 'Group', [task['Group'] for task in item['Tasks']])
                per.insert(0, 'Version', version)
                per.insert(0, 'Round', r)
                grouped.append(per)
    summary = []
    for version, p in oof.items():
        require(p.notna().all().all(), '完整 OOF 缺少记录或标签概率')
        p.rename_axis('sig_id').reset_index().to_parquet(predictions / f'{version}_oof.parquet', index=False)
        for name, mask in (('OOF', pd.Series(True, index=frame.index)), ('完全未见药物', all_unseen)):
            case, *_ = evaluate(base.labels.loc[mask], p.loc[mask], oof['prior'].loc[mask], frame.drug_id.loc[mask])
            summary.append(dict(Scope=name, Version=version, **case))
    pd.DataFrame(cases).to_csv(run_dir / 'round_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(run_dir / 'oof_summary.csv', index=False, encoding='utf-8-sig')
    pd.concat(grouped, ignore_index=True).to_csv(run_dir / 'label_round_metrics.csv', index=False, encoding='utf-8-sig')


def test_prediction(data_dir, run_dir, executable):
    frozen = read_frozen(run_dir)
    raw = feature_input(data_dir / 'test_features.csv')
    template = pd.read_csv(data_dir / 'sample_submission.csv', dtype={'sig_id': str}).set_index('sig_id', verify_integrity=True)
    labels = frozen['Labels']
    require(list(template) == labels and template.index.symmetric_difference(raw.index).empty, '官方提交模板不匹配')
    treated = template.index[raw.loc[template.index, 'cp_type'].eq('trt_cp')]
    predictions = run_dir / 'test_predictions'
    predictions.mkdir(exist_ok=True)
    rounds = []
    for r, item in enumerate(frozen['Rounds']):
        folder = run_dir / f'round_{r}'
        p = pd.DataFrame(0., index=template.index, columns=labels)
        if len(treated):
            np.save(folder / 'test_X.npy', feature_matrix(raw.loc[treated], folder, item), allow_pickle=False)
            worker(executable, 'test', run_dir, r)
            with np.load(folder / 'test_predictions.npz', allow_pickle=False) as data:
                p.loc[treated] = data['v23']
        p.rename_axis('sig_id').reset_index().to_parquet(predictions / f'round_{r}.parquet', index=False)
        rounds.append(p.to_numpy())
    result = pd.DataFrame(np.mean(rounds, axis=0), index=template.index, columns=labels)
    require(result.index.equals(template.index) and result.loc[~result.index.isin(treated)].eq(0).all().all(), '提交文件对照组验收失败')
    result.to_csv(predictions / 'submission_lightgbm_E_v23.csv', index_label='sig_id')

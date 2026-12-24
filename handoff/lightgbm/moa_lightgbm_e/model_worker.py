"""在独立的 LightGBM 环境训练标签模型并应用冻结的树前缀。"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .common import digest, read_frozen, read_json, write_json
from .splits import require
from .trainer import train_one


def train_round(round_dir, config):
    support = read_json(round_dir / 'support.json')
    tasks = support['Tasks']
    models = round_dir / 'models'
    models.mkdir()
    logs = round_dir / 'training_logs'
    logs.mkdir()
    with np.load(round_dir / 'train.npz', allow_pickle=False) as data:
        x = tuple(np.ascontiguousarray(data[role + '_X']) for role in ('fit', 'internal_val'))
        y = tuple(data[role + '_y'] for role in ('fit', 'internal_val'))
    inner = np.empty(y[1].shape, dtype=np.float64)
    for j, task in enumerate(tasks):
        task.update(Best=0, Model_SHA256=None)
        if task['Group'] == 'G0':
            inner[:, j] = task['Prior']
            continue
        model, best, elapsed, history = train_one(
            lgb, x, (y[0][:, j], y[1][:, j]), support['Features'], config['Params'], config['Settings']
        )
        path = models / f'{j:03d}.txt'
        model.save_model(str(path), num_iteration=best)
        model = lgb.Booster(model_file=str(path))
        require(model.num_trees() == best, f'保存的有效树数不符 {j}')
        task.update(Best=best, Model_SHA256=digest(path), Train_Seconds=elapsed, Trained_Iterations=len(history))
        inner[:, j] = model.predict(x[1], num_iteration=best, num_threads=config['Params']['num_threads'])
        history.to_csv(logs / f'{j:03d}.csv', index=False, encoding='utf-8-sig')
    np.save(round_dir / 'internal_val_predictions.npy', inner, allow_pickle=False)
    write_json(round_dir / 'trained.json', support)


def score_round(matrix, frozen_round, model_path, threads, versions):
    tasks = frozen_round['Tasks']
    results = {version: np.empty((len(matrix), len(tasks)), dtype=np.float64) for version in versions}
    for j, task in enumerate(tasks):
        if task['Group'] == 'G0':
            require(task['Best'] == task['V23'] == 0, f'Fallback 的树数量不符 {j}')
            for result in results.values():
                result[:, j] = task['Prior']
            continue
        if not any(version != 'prior' for version in versions):
            results['prior'][:, j] = task['Prior']
            continue
        path = model_path(j, task)
        require(digest(path) == task['Model_SHA256'], f'模型摘要不符 {j}')
        model = lgb.Booster(model_file=str(path))
        require(model.num_trees() == task['Best'] and model.feature_name() == frozen_round['Features']
                and 1 <= task['V23'] <= task['Best'], f'有效树数或特征列序异常 {j}')
        sizes = {'v22a': task['Best'], 'v23': task['V23']}
        cached = {}
        for version, result in results.items():
            if version == 'prior':
                result[:, j] = task['Prior']
                continue
            count = sizes[version]
            if count not in cached:
                cached[count] = model.predict(matrix, num_iteration=count, num_threads=threads)
            result[:, j] = cached[count]
    for result in results.values():
        require(np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all(), '预测概率越界')
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('train', 'outer', 'test'))
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('number', type=int, choices=range(5))
    args = parser.parse_args()
    round_dir = args.run_dir / f'round_{args.number}'
    if args.action == 'train':
        train_round(round_dir, read_json(args.run_dir / 'training_config.json'))
        return
    frozen = read_frozen(args.run_dir)
    require(lgb.__version__ == frozen['LightGBM'], '预测环境 LightGBM 版本与训练环境不符')
    matrix = np.ascontiguousarray(np.load(round_dir / f'{args.action}_X.npy', allow_pickle=False))
    versions = ('v22a', 'v23', 'prior') if args.action == 'outer' else ('v23',)
    predictions = score_round(matrix, frozen['Rounds'][args.number],
                              lambda j, task: round_dir / 'models' / f'{j:03d}.txt', frozen['Threads'], versions)
    np.savez(round_dir / f'{args.action}_predictions.npz', **predictions)


if __name__ == '__main__':
    main()

"""用正式 E 分折和冻结树数复现指定 Refit 轮次。"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from moa_lightgbm_e.common import digest, read_json, write_json
from moa_lightgbm_e.feature_pipeline import FEATURE_COLUMNS, fit_transform, transform
from moa_lightgbm_e.pipeline import feature_input, train_inputs
from moa_lightgbm_e.splits import require


def prepare(data_dir, folds_path, config, plan):
    require(digest(folds_path) == plan["Fold_SHA256"], "正式 E 分折摘要不符")
    _, base = train_inputs(data_dir)
    folds = pd.read_csv(folds_path, dtype={"sig_id": str}).set_index("sig_id", verify_integrity=True)
    role = folds[f"round_{plan['Round']}"]
    require(set(role.index) == set(base.labels.index) and list(base.labels) == config["Labels"]
            and list(FEATURE_COLUMNS) == config["Features"], "样本、标签或特征列序不符")
    pool = role.index[role.isin(("fit", "internal_val"))]
    outer = role.index[role.eq("outer_val")]
    require(len(pool) == plan["Train_Rows"] and len(outer) == plan["Outer_Rows"]
            and len(pool) + len(outer) == len(folds), "合并训练池或外验记录数不符")
    labels = base.labels.loc[pool]
    pos = labels.sum().to_numpy()
    np.testing.assert_array_equal((pos + .5) / (len(pool) + 1), plan["Prior"])
    np.testing.assert_array_equal((pos == 0) | (pos == len(pool)), plan["Fallback"])
    raw = feature_input(data_dir / "train_features.csv")
    x, pipeline = fit_transform(raw.loc[pool])
    outer_x = transform(raw.loc[outer], pipeline)
    return x.to_numpy(dtype=float), labels.to_numpy(), outer_x.to_numpy(dtype=float), outer, pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--round", type=int, choices=range(5), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    import lightgbm as lgb

    path = Path(__file__).resolve().parent / "config/refit_config.json"
    require(digest(path) == path.with_suffix(".sha256").read_text().strip(), "Refit 冻结配置摘要不符")
    config = read_json(path)
    plan, = [item for item in config["Rounds"] if (item["Seed"], item["Round"]) == (args.seed, args.round)]
    require(lgb.__version__ == plan["Training_Environment"]["lightgbm"], "LightGBM 版本不符")
    x, y, outer, ids, pipeline = prepare(args.data_dir, args.folds, config, plan)
    dest = args.out_dir
    models = dest / "models"
    models.mkdir(parents=True)
    joblib.dump(pipeline, dest / "cell_pca_pipeline.joblib", compress=3)
    params, features = config["Params"], config["Features"]
    dataset = lgb.Dataset(np.ascontiguousarray(x), params=params, feature_name=features, free_raw_data=False)
    predictions = np.empty((len(outer), len(config["Labels"])), dtype=np.float64)
    tasks = []
    for j, (label, k, prior) in enumerate(zip(config["Labels"], plan["Trees"], plan["Prior"], strict=True)):
        task = dict(MoA=label, Used_Trees=k, Prior=prior)
        require((k == 0) == plan["Fallback"][j], "回退任务冻结树数异常")
        if k == 0:
            predictions[:, j] = prior
        else:
            dataset.set_label(np.ascontiguousarray(y[:, j]))
            model = lgb.train(params, dataset, num_boost_round=k)
            require(model.num_trees() == k and model.feature_name() == features, "模型树数或特征列序异常")
            file = models / f"{label}.txt"
            model.save_model(str(file), num_iteration=k)
            model = lgb.Booster(model_file=str(file))
            eps = config["Clip"]
            predictions[:, j] = np.clip(model.predict(outer, num_iteration=k, num_threads=params["num_threads"]),
                                        eps, 1 - eps)
            task["Model_SHA256"] = digest(file)
        tasks.append(task)
    np.savez_compressed(dest / "outer_predictions.npz", sig_id=ids.to_numpy(dtype=str),
                        probabilities=predictions, labels=np.asarray(config["Labels"]))
    write_json(dest / "completed.json", dict(Seed=args.seed, Round=args.round, Frozen_SHA256=digest(path), Tasks=tasks))


if __name__ == "__main__":
    main()

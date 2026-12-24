"""用 E-V2.3-Refit 的五轮或十轮模型预测官方测试集。"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

from kaggle_moa_v23_runtime import FEATURES, align_test, need, transform_numeric, validate_prob


def read_config(archive, seed):
    config = json.loads(archive.read("inference_config.json"))
    need(config["Version"] == "E-V2.3-Refit" and config["Seed"] == seed
         and config["LightGBM"] == lgb.__version__ and config["Features"] == FEATURES,
         "Refit 包版本、种子、LightGBM 或特征列序不符")
    need(len(config["Labels"]) == len(set(config["Labels"])) == 206
         and [r["Round"] for r in config["Rounds"]] == list(range(5)), "标签或轮次异常")
    return config


def predict_round(archive, config, number, raw):
    round_plan = config["Rounds"][number]
    labels = config["Labels"]
    need(round_plan["Seed"] == config["Seed"] and len(round_plan["Tasks"]) == len(labels),
         "轮次种子或任务数不符")
    x = transform_numeric(raw, round_plan["Transformer"])
    p = np.empty((len(raw), len(labels)), dtype=np.float64)
    for j, (label, task) in enumerate(zip(labels, round_plan["Tasks"], strict=True)):
        k = task["Used_Trees"]
        need(task["MoA"] == label and type(k) is int and k >= 0, "标签顺序或树数不符")
        if k == 0:
            need("Bundle_Path" not in task and 0 < task["Prior"] < 1, "回退任务不符")
            p[:, j] = task["Prior"]
            continue
        data = archive.read(task["Bundle_Path"])
        need(len(data) == task["Bytes"] and hashlib.sha256(data).hexdigest() == task["Bundle_SHA256"],
             f"模型文件摘要不符：第 {number} 轮 {label}")
        model = lgb.Booster(model_str=data.decode("utf-8"))
        need(model.num_trees() == k and model.feature_name() == FEATURES, "模型树数或特征列不符")
        p[:, j] = np.clip(model.predict(x, num_iteration=k, num_threads=4), config["Clip"], 1 - config["Clip"])
    validate_prob(p, (len(raw), len(labels)))
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("seed42", "seed43", "both"), default="seed42")
    bundle = Path(__file__).resolve().parent / "models/refit"
    for seed in (42, 43):
        parser.add_argument(f"--bundle-seed{seed}", type=Path,
                            default=bundle / f"seed{seed}/moa_e_v23_refit_seed{seed}_inference_assets.zip")
    parser.add_argument("--test-features", required=True, type=Path)
    parser.add_argument("--sample-submission", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    test = pd.read_csv(args.test_features, dtype={"sig_id": str})
    sample = pd.read_csv(args.sample_submission, dtype={"sig_id": str})
    predictions = []
    for seed in (42, 43) if args.mode == "both" else (int(args.mode[-2:]),):
        with ZipFile(getattr(args, f"bundle_seed{seed}")) as archive:
            config = read_config(archive, seed)
            labels = config["Labels"]
            raw = align_test(test, sample, labels)
            predictions.extend(predict_round(archive, config, rnd, raw) for rnd in range(5))
    p = np.mean(predictions, axis=0, dtype=np.float64)
    p[raw.cp_type.eq("ctl_vehicle").to_numpy()] = 0.0
    validate_prob(p, (len(sample), len(labels)))
    result = pd.DataFrame(p, columns=labels)
    result.insert(0, "sig_id", sample.sig_id)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

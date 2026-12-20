#!/usr/bin/env python3
"""从官方 CSV 复现 LightGBM E-V2.3 的五轮训练、评估和测试推断。"""

import argparse
from pathlib import Path
import sys

from moa_lightgbm_e import pipeline
from moa_lightgbm_e.oof_contract import publish_oof_contract


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("split", "train", "evaluate", "predict", "all"))
    parser.add_argument("--data-dir", type=Path, required=True, help="官方 CSV 所在目录")
    parser.add_argument("--out-dir", type=Path, required=True, help="该种子的运行目录")
    parser.add_argument("--seed", type=int, choices=(42, 43), default=42, help="E 分折种子")
    parser.add_argument("--lightgbm-python", default=sys.executable, help="LightGBM Python 可执行文件")
    args = parser.parse_args(argv)
    data_dir = args.data_dir.resolve()
    run_dir = args.out_dir.resolve()
    executable = str(Path(args.lightgbm_python).resolve())

    if args.stage == "split":
        pipeline.split_output(data_dir, run_dir / "folds_E.csv", args.seed)
        return 0
    if args.stage in {"train", "all"}:
        pipeline.train(data_dir, run_dir, args.seed, executable)
    else:
        frozen = pipeline.read_frozen(run_dir)
        if frozen["Seed"] != args.seed:
            parser.error(f"运行目录的冻结分折种子为 {frozen['Seed']}，请传入对应 --seed")
    if args.stage in {"evaluate", "all"}:
        pipeline.outer_evaluation(data_dir, run_dir, executable)
        publish_oof_contract(run_dir)
    if args.stage == "predict":
        pipeline.test_prediction(data_dir, run_dir, executable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

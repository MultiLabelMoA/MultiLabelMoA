"""整夜实验流水线总控。

顺序调度五个阶段, 每个阶段在独立子进程中运行 (互不污染内存与 CUDA 上下文):

    1. src/build_features.py        B 模块: 特征工程
    2. src/train_main.py            C 模块: 5 个模型 × 5 折 + 超参调优
    3. src/run_ablations.py         三类消融实验
    4. src/run_active_learning.py   主动学习模拟
    5. src/summarize.py             生成 results/OVERNIGHT_SUMMARY.md

单个阶段失败不会中断整条流水线: 打印完整 traceback 到该阶段的日志, 记录状态后继续。
所有进度与关键指标写入 ``results/overnight.log``, 每阶段的完整 stdout 另存
``results/logs/<stage>.log``。

用法:
    python run_overnight.py                 # 完整整夜实验
    python run_overnight.py --quick         # 极小 epoch 的流程自检 (输出到 results_quick/)
    python run_overnight.py --stages features,train
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import common  # noqa: E402

STAGES: list[tuple[str, str, str]] = [
    ("features", "B 模块 | 特征工程", "build_features.py"),
    ("train", "C 模块 | 主模型五折训练", "train_main.py"),
    ("ablations", "模块 3 | 三类消融实验", "run_ablations.py"),
    ("active_learning", "模块 4 | 主动学习模拟", "run_active_learning.py"),
    ("summary", "模块 5 | 汇总验收报告", "summarize.py"),
]


def stage_args(key: str, epochs: int | None, resume: bool) -> list[str]:
    """每个阶段只接收自己支持的参数, 避免 argparse 报未知参数。"""
    args: list[str] = []
    if epochs is not None and key in ("train", "ablations", "active_learning"):
        args.extend(["--epochs", str(epochs)])
    if resume and key == "train":
        args.append("--resume")
    return args


def run_stage(
    key: str,
    title: str,
    script: str,
    results_dir: Path,
    quick: bool,
    extra_args: list[str],
) -> dict:
    """以子进程运行一个阶段, 返回状态记录。"""
    logs_dir = results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stage_log = logs_dir / f"{key}.log"

    cmd = [sys.executable, str(SRC / script), "--results-dir", str(results_dir)]
    if quick:
        cmd.append("--quick")
    cmd.extend(extra_args)

    common.banner(f"阶段 [{key}] {title}")
    common.log(f"[stage] 命令: {' '.join(cmd)}")
    common.log(f"[stage] 子进程输出: {stage_log}")

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["MOA_RESULTS_DIR"] = str(results_dir)

    started = time.time()
    status = "ok"
    error = ""
    try:
        with stage_log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n{'=' * 78}\n{time.strftime('%Y-%m-%d %H:%M:%S')} | {title}\n{'=' * 78}\n")
            fh.flush()
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        if proc.returncode != 0:
            status = "failed"
            error = f"子进程退出码 {proc.returncode}"
    except KeyboardInterrupt:
        status = "interrupted"
        error = "用户中断"
    except Exception as exc:  # noqa: BLE001 - 任何异常都要记录下来并继续后续阶段
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        common.log("[stage] 完整 traceback:")
        for line in traceback.format_exc().splitlines():
            common.log(f"    {line}")

    elapsed = time.time() - started
    if status != "ok":
        common.log(f"[stage] {key} 失败: {error}")
        try:
            tail = stage_log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            common.log(f"[stage] {key} 日志末尾 ({stage_log}):")
            for line in tail:
                common.log(f"    {line}")
        except Exception:  # noqa: BLE001
            pass
    else:
        common.log(f"[stage] {key} 完成, 耗时 {elapsed / 60:.1f} 分钟")

    return {"stage": key, "title": title, "status": status, "error": error, "seconds": round(elapsed, 1)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MoA 整夜实验流水线")
    parser.add_argument("--quick", action="store_true", help="极小 epoch 的流程自检")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--stages", default=None, help="逗号分隔的阶段名, 默认全部")
    parser.add_argument("--epochs", type=int, default=None, help="透传给各阶段的 epoch 上限")
    parser.add_argument("--resume", action="store_true", help="透传给 train_main, 跳过已有 OOF")
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir) if args.results_dir else (
        ROOT / ("results_quick" if args.quick else "results")
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    common.configure(results_dir, quick=args.quick)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    selected = [s.strip() for s in args.stages.split(",")] if args.stages else [s[0] for s in STAGES]
    unknown = [s for s in selected if s not in {s[0] for s in STAGES}]
    if unknown:
        raise SystemExit(f"未知阶段 {unknown}, 可选: {[s[0] for s in STAGES]}")

    t_start = time.time()
    common.banner("MoA 整夜实验流水线启动")
    device = common.get_device()
    common.log(f"[setup] 工作目录: {ROOT}")
    common.log(f"[setup] 结果目录: {results_dir}")
    common.log(f"[setup] 模式: {'快速自检 (quick)' if args.quick else '完整实验'}")
    common.log(f"[setup] 设备: {device}")
    common.log(f"[setup] 阶段: {selected}")
    common.log(f"[setup] 全局种子: {common.SEED}")

    records: list[dict] = []
    for key, title, script in STAGES:
        if key not in selected:
            continue
        record = run_stage(
            key, title, script, results_dir, args.quick, stage_args(key, args.epochs, args.resume)
        )
        records.append(record)
        (results_dir / "stage_status.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    total = time.time() - t_start
    common.banner("流水线结束")
    for record in records:
        common.log(
            f"[status] {record['stage']:<16} {record['status']:<10} "
            f"{record['seconds'] / 60:6.1f} 分钟  {record['error']}"
        )
    failed = [r for r in records if r["status"] != "ok"]
    common.log(f"[status] 总耗时 {total / 60:.1f} 分钟, 成功 {len(records) - len(failed)}/{len(records)} 个阶段")

    report = results_dir / "OVERNIGHT_SUMMARY.md"
    if report.is_file():
        common.log(f"[output] 验收报告: {report}")
    common.log(f"[output] 日志: {results_dir / 'overnight.log'}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Push large v2/v3 branches in small chunks.

GitHub SSH uploads of ~0.5-2 GB from this machine sometimes reset.  This script
creates temporary orphan commits, each containing one small chunk of the target
tree, pushes them one by one, then pushes the final branch (whose objects are
already on the remote) and deletes the temporary remote branches.

Usage:
  python tools/push_chunked.py --target v2-aux-multitask
  python tools/push_chunked.py --target v3-muon
  python tools/push_chunked.py --target v2-aux-multitask --only 0   # test one chunk
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".scratch"
INDEX = SCRATCH / f"index_push_chunk_{os.getpid()}"


def run(args: list[str], env: dict | None = None, check: bool = True, capture: bool = False):
    e = os.environ.copy()
    if env:
        e.update(env)
    print("+", " ".join(args), flush=True)
    return subprocess.run(args, cwd=str(ROOT), env=e, text=True, check=check,
                          capture_output=capture, encoding="utf-8", errors="replace")


def git_out(args: list[str], env: dict | None = None) -> str:
    e = os.environ.copy()
    if env:
        e.update(env)
    return subprocess.check_output(["git", *args], cwd=str(ROOT), env=e, text=True,
                                   encoding="utf-8", errors="replace")


def chunk_dirs_for_v2() -> list[list[str]]:
    return [[f"results/aux_sweep/seed{s}/{sp}"]
            for s in [42, 43, 44] for sp in ["drug_group", "Dplus", "E"]]


def chunk_dirs_for_v3() -> list[list[str]]:
    chunks: list[list[str]] = [[f"results/muon_sweep/three/{sp}"]
                               for sp in ["drug_group", "Dplus", "E"]]
    # group muon_pilot trial directories by weight size, target ~220 MB per chunk
    trial_dirs = []
    for t in sorted((ROOT / "results" / "muon_pilot").iterdir()):
        if not t.is_dir():
            continue
        w = sum(f.stat().st_size for f in t.rglob("*.pt"))
        trial_dirs.append((t.name, w))
    cur: list[str] = []
    cur_bytes = 0
    target = 220 * 1024 * 1024
    for name, w in trial_dirs:
        if cur and cur_bytes + w > target:
            chunks.append([f"results/muon_pilot/{n}" for n in cur])
            cur, cur_bytes = [], 0
        cur.append(name)
        cur_bytes += w
    if cur:
        chunks.append([f"results/muon_pilot/{n}" for n in cur])
    return chunks


def make_temp_commit(target: str, all_chunks: list[list[str]], keep: list[str], temp_branch: str) -> str:
    if INDEX.exists():
        INDEX.unlink()
    env = {"GIT_INDEX_FILE": str(INDEX)}
    run(["git", "read-tree", target], env=env)
    remove = []
    keep_set = set(keep)
    for ch in all_chunks:
        for p in ch:
            if p not in keep_set:
                remove.append(p)
    if remove:
        run(["git", "rm", "--cached", "-r", "--ignore-unmatch", *remove], env=env, capture=True)
    tree = git_out(["write-tree"], env=env).strip()
    commit = git_out(["commit-tree", tree, "-m", f"{target} push chunk ({len(keep)} dirs)"]).strip()
    run(["git", "branch", "-f", temp_branch, commit])
    INDEX.unlink(missing_ok=True)
    return commit


def push(branch: str, retries: int = 2) -> bool:
    for attempt in range(1, retries + 1):
        print(f"\n=== push {branch} attempt {attempt}/{retries} ===", flush=True)
        r = subprocess.run(["git", "push", "-u", "origin", branch], cwd=str(ROOT),
                           text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            print(f"[push ok] {branch}", flush=True)
            return True
        print(f"[push failed] {branch} exit={r.returncode}", flush=True)
        time.sleep(5)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=["v2-aux-multitask", "v3-muon"])
    ap.add_argument("--only", type=int, default=None, help="only push this chunk index (test)")
    args = ap.parse_args(argv)

    target = args.target
    chunks = chunk_dirs_for_v2() if target == "v2-aux-multitask" else chunk_dirs_for_v3()
    print(f"target={target}, chunks={len(chunks)}", flush=True)
    for i, ch in enumerate(chunks):
        w = sum(f.stat().st_size for d in ch for f in (ROOT / d).rglob("*.pt"))
        print(f"  chunk {i:02d}: {len(ch)} dirs, {w/1e6:.0f} MB weights, first={ch[0]}", flush=True)

    indices = [args.only] if args.only is not None else list(range(len(chunks)))
    temp_branches: list[str] = []
    try:
        for i in indices:
            temp = f"{target}-push{i:02d}"
            temp_branches.append(temp)
            make_temp_commit(target, chunks, chunks[i], temp)
            if not push(temp):
                print(f"[abort] chunk {i} failed; temp branches kept: {temp_branches}", flush=True)
                return 1
        if args.only is None:
            if not push(target):
                print("[abort] final target push failed", flush=True)
                return 1
    finally:
        # Clean temp branches (remote + local) only on full success path; on failure keep for retry.
        if args.only is None and len(temp_branches) == len(chunks):
            for temp in temp_branches:
                subprocess.run(["git", "push", "origin", "--delete", temp], cwd=str(ROOT),
                               text=True, encoding="utf-8", errors="replace", stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                subprocess.run(["git", "branch", "-D", temp], cwd=str(ROOT),
                               text=True, encoding="utf-8", errors="replace", stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

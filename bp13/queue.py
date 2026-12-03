from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from .config import IN_DOMAIN, STUDENTS, records_path, raw_path, results_dir, run_name, runs
from .utils import done_ids, get_logger, read_jsonl

log = get_logger("queue")


def priority(r: dict) -> tuple:
    main2b = r["student"] in ("qwen2b", "gemmaE2b")
    return (r["teacher"] != "clef", r["seed"] == 3, not main2b, r["seed"], r["student"], r["arm"])


def teacher_ready(run: str, teacher: str, limit=None) -> bool:
    for task in IN_DOMAIN:
        for split in ("train", "pool"):
            need = len(read_jsonl(records_path(task, split)))
            need = min(need, limit) if limit else need
            if len(done_ids(raw_path(run, teacher, task, split))) < need:
                return False
    return True


def claim(lock_dir, name) -> bool:
    try:
        fd = os.open(lock_dir / f"{name}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--only-base", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="pilot: items per task and split")
    args = ap.parse_args()
    done_dir = results_dir(args.run_name) / "runs"
    lock_dir = results_dir(args.run_name) / "locks"
    done_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    todo = ([{"student": s, "arm": "base", "teacher": "clef", "seed": 1} for s in STUDENTS] if args.only_base
            else sorted(runs(), key=priority))
    while True:
        pending = []
        for r in todo:
            name = f"{r['student']}-base" if r["arm"] == "base" else run_name(r)
            if (done_dir / f"{name}.json").exists():
                continue
            pending.append((r, name))
        if not pending:
            log.info("GPU %d: all runs finished", args.gpu)
            return
        started = False
        for r, name in pending:
            if r["arm"] in ("T", "M") and not teacher_ready(args.run_name, r["teacher"], args.limit):
                continue
            if not claim(lock_dir, name):
                continue
            log.info("GPU %d: starting %s", args.gpu, name)
            cmd = [sys.executable, "-m", "bp13.student", "--student", r["student"], "--arm", r["arm"], "--teacher",
                   r["teacher"], "--seed", str(r["seed"]), "--run-name", args.run_name]
            if args.max_steps:
                cmd += ["--max-steps", str(args.max_steps)]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            rc = subprocess.call(cmd, env=env)
            if rc != 0:
                log.error("GPU %d: %s failed (exit %d); lock kept, inspect the log, delete the lock to retry", args.gpu, name, rc)
            started = True
            break
        if not started:
            if all(p[1] and (lock_dir / f"{p[1]}.lock").exists() for p in pending):
                log.info("GPU %d: remaining runs are claimed by other workers", args.gpu)
                return
            log.info("GPU %d: waiting for teacher labels (%d runs pending)", args.gpu, len(pending))
            time.sleep(600)


if __name__ == "__main__":
    main()

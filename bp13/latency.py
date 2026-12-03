from __future__ import annotations

import argparse
import json
import time

from .config import GPU_HOUR_USD, IN_DOMAIN, STUDENTS, records_path, results_dir
from .readout import char_token_ids
from .student import load_model, make_scorer, prompt_ids, truncate_text
from .utils import get_logger, read_jsonl

log = get_logger("latency")
CPU_HOUR_USD = 0.40
MAC_HOUR_USD = 0.05


def prompts(n: int) -> list[dict]:
    per = max(1, n // len(IN_DOMAIN))
    return [r for t in IN_DOMAIN for r in read_jsonl(records_path(t, "test"))[:per]]


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cuda", "cpu", "mps"], required=True)
    ap.add_argument("--threads", type=int, default=36)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--students", default="all")
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--model-override", default=None, help="Mac preflight only (see bp13.student)")
    ap.add_argument("--batches", default=None, help="comma list; default 1,32 on cuda (plan: GPU batch 1 and 32), else 1")
    args = ap.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    price = {"cuda": GPU_HOUR_USD, "cpu": CPU_HOUR_USD, "mps": MAC_HOUR_USD}[args.device]
    batches = [int(b) for b in args.batches.split(",")] if args.batches else ([1, 32] if args.device == "cuda" else [1])
    students = list(STUDENTS) if args.students == "all" else args.students.split(",")
    out = results_dir(args.run_name) / "latency" / f"{args.device}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = prompts(args.n)
    for s in students:
        dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
        tok, model = load_model(args.model_override or STUDENTS[s], args.device, dtype)
        model.eval()
        cids = char_token_ids(tok)
        pre = [prompt_ids(tok, truncate_text(r, tok)) for r in recs]
        for bs in batches:
            scorer = make_scorer(model, tok, cids, args.device, bs)
            scorer(pre[:2], [len(r["options"]) for r in recs[:2]])
            if args.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for k in range(0, len(pre), bs):
                scorer(pre[k:k + bs], [len(r["options"]) for r in recs[k:k + bs]])
            if args.device == "cuda":
                torch.cuda.synchronize()
            sec = (time.perf_counter() - t0) / len(pre)
            row = {"student": s, "device": args.device, "threads": args.threads if args.device == "cpu" else None,
                   "batch": bs, "n": len(pre), "ms_per_decision": 1000 * sec, "usd_per_million": sec * price / 3600 * 1e6}
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            log.info("%s %s batch %d: %.1f ms/decision", s, args.device, bs, 1000 * sec)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

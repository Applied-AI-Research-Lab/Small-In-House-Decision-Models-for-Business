from __future__ import annotations

import random

from ..config import SEED
from ..utils import append_jsonl, get_logger
from .common import base_parser, jobs, pred_row

log = get_logger("baselines")


def run_mock(task, recs, out, key="mock"):
    rows = []
    for r in recs:
        rng = random.Random(f"{SEED}-{key}-{r['id']}")
        w = [rng.random() for _ in r["options"]]
        w[r["options"].index(r["gold"])] += 0.6 * len(r["options"]) ** 0.5
        rows.append(pred_row(r, key, {o: x / sum(w) for o, x in zip(r["options"], w)}, 0.001,
                             input_tokens=len(r["state"]) // 4))
    append_jsonl(out, rows)


def main():
    ap = base_parser("Mock")
    ap.add_argument("--which", choices=["mock"], required=True)
    ap.add_argument("--as", dest="key", choices=["mock", "clef", "pplx"], default="mock")
    args = ap.parse_args()
    for task, cond, recs, out in jobs(args, args.key):
        run_mock(task, recs, out, args.key)
        log.info("done %s", out)


if __name__ == "__main__":
    main()

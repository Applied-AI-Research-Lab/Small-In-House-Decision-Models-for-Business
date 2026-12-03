from __future__ import annotations

import argparse

import numpy as np

from ..config import HF_MODELS, IN_DOMAIN, MODERNBERT, SEED, raw_path, records_path
from ..utils import Timer, append_jsonl, done_ids, get_logger, read_jsonl
from .common import pred_row

log = get_logger("modernbert")
MODEL_KEY = "modernbert"


def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=HF_MODELS["modernbert"])
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    for task in IN_DOMAIN:
        outs = {s: raw_path(args.run_name, MODEL_KEY, task, s) for s in ("val", "test")}
        evals = {s: read_jsonl(records_path(task, s))[: args.limit or None] for s in outs}
        if all(len(done_ids(outs[s])) >= len(evals[s]) for s in outs):
            continue
        train = read_jsonl(records_path(task, "train"))[: args.limit or None]
        labels = train[0]["options"]
        torch.manual_seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=MODERNBERT["lr"], weight_decay=MODERNBERT["weight_decay"])
        bs = MODERNBERT["batch_size"]
        steps = int(np.ceil(len(train) / bs)) * MODERNBERT["epochs"]
        steps = min(steps, args.max_steps) if args.max_steps else steps
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
        rng = np.random.default_rng(SEED)
        model.train()
        step = 0
        with Timer() as tt:
            while step < steps:
                for k in range(0, len(train), bs):
                    if step >= steps:
                        break
                    if k == 0:
                        order = rng.permutation(len(train))
                    b = [train[i] for i in order[k:k + bs]]
                    enc = tok([r["text"] for r in b], truncation=True, max_length=MODERNBERT["max_length"], padding=True,
                              return_tensors="pt").to(device)
                    y = torch.tensor([labels.index(r["gold"]) for r in b], device=device)
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                        loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
                    loss.backward(); opt.step(); sched.step(); opt.zero_grad()
                    step += 1
        log.info("%s: trained %d steps on %d items (%.0f s)", task, step, len(train), tt.seconds)
        model.eval()
        for s, recs in evals.items():
            rows = []
            for k in range(0, len(recs), 64):
                b = recs[k:k + 64]
                enc = tok([r["text"] for r in b], truncation=True, max_length=MODERNBERT["max_length"], padding=True,
                          return_tensors="pt").to(device)
                with Timer() as t, torch.inference_mode():
                    P = model(**enc).logits.float().softmax(-1).cpu().numpy()
                rows += [pred_row(r, MODEL_KEY, dict(zip(labels, map(float, p))), t.seconds / len(b)) for r, p in zip(b, P)]
            append_jsonl(outs[s], rows)
        del model, opt


if __name__ == "__main__":
    main()

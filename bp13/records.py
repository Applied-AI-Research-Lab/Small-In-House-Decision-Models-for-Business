from __future__ import annotations

import json

from .config import TASKS, TASKS_DIR, records_path
from .utils import get_logger, read_jsonl, write_jsonl

log = get_logger("records")


def meta_of(task: str) -> dict:
    return json.loads((TASKS_DIR / task / "meta.json").read_text())


def record(task: str, split: str, row: dict, meta: dict) -> dict:
    return {"id": row["id"], "task": task, "condition": split, "qtype": "choice", "text": row["text"],
            "state": meta["prefix"] + row["text"], "gold": row["label"], "instructions": meta["instructions"],
            "options": list(meta["labels"]), "criteria": dict(meta["criteria"]), "meta": {}}


def main():
    for task in TASKS:
        meta = meta_of(task)
        for split in ("train", "val", "test", "pool"):
            p = TASKS_DIR / task / f"{split}.jsonl"
            if p.exists():
                recs = [record(task, split, r, meta) for r in read_jsonl(p)]
                assert all(r["gold"] in r["options"] for r in recs), (task, split)
                write_jsonl(records_path(task, split), recs)
                log.info("%s/%s: %d records", task, split, len(recs))


if __name__ == "__main__":
    main()

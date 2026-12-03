import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
F = {}
IN = ["banking77", "bitext", "tw_sentiment", "tw_topic", "cfpb"]
HO = ["phrasebank", "fomc", "clinc150"]


def put(k, v):
    F[k] = v
    print(f"{k}: {str(v)[:420]}", flush=True)


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


norm = lambda t: re.sub(r"\s+", " ", str(t)).strip().lower()
TK = {}
for t in IN + HO:
    for sp in ("train", "val", "test", "pool"):
        p = ROOT / f"data/tasks/{t}/{sp}.jsonl"
        if p.exists():
            TK[(t, sp)] = jl(p)
put("split_sizes", {f"{t}/{sp}": len(v) for (t, sp), v in TK.items()})
put("n_labels", {t: len(json.loads((ROOT / f"data/tasks/{t}/meta.json").read_text())["labels"]) for t in IN + HO})
dis = {}
for t in IN:
    S = {sp: {norm(r["text"]) for r in TK[(t, sp)]} for sp in ("train", "val", "test", "pool")}
    dis[t] = sum(len(S[a] & S[b]) for i, a in enumerate(S) for b in list(S)[i + 1:])
put("split_overlaps_normalised", dis)
strat = {}
for t in IN:
    base = Counter(r["label"] for r in TK[(t, "train")])
    tot = sum(base.values())
    te = Counter(r["label"] for r in TK[(t, "test")])
    strat[t] = max(abs(te[k] / 1000 - v / tot) for k, v in base.items())
put("stratification_max_share_diff_test_vs_train", strat)
put("pool_total", sum(len(TK[(t, "pool")]) for t in IN))
put("train_total", sum(len(TK[(t, "train")]) for t in IN))
put("test_in_domain_total", sum(len(TK[(t, "test")]) for t in IN))
put("test_held_out_total", sum(len(TK[(t, "test")]) for t in HO))
put("val_total", sum(len(TK[(t, "val")]) for t in IN))
recn = {f"{t}/{sp}": len(jl(p)) for t in IN + HO for sp in ("train", "val", "test", "pool") for p in [ROOT / f"data/records/{t}/{sp}.jsonl"] if p.exists()}
put("records_equal_tasks", all(recn[k] == len(TK[tuple(k.split("/"))]) for k in recn))
cf = jl(ROOT / "data/tasks/cfpb/test.jsonl")
put("cfpb_text_chars", {"median": float(np.median([len(r["text"]) for r in cf])), "max": max(len(r["text"]) for r in cf)})
CFG = (ROOT / "bp13/config.py").read_text()
put("cfpb_window", re.search(r'CFPB_DATE_MIN, CFPB_DATE_MAX = "([\d-]+)", "([\d-]+)"', CFG).groups())
RAW = ROOT / "results/main/raw"
files = sorted(RAW.glob("*/*/*.jsonl"))
put("raw_files", len(files))
miss = dup = err = 0
mass_low, mass_n, scorer = 0, 0, Counter()
tok = Counter()
ndec = Counter()
pp = {"pplx": {}, "pplx_api": {}}
for f in files:
    m, t, sp = f.parent.parent.name, f.parent.name, f.stem
    rows = jl(f)
    ids = [r["id"] for r in rows if not r.get("error")]
    err += sum(1 for r in rows if r.get("error"))
    dup += len(ids) - len(set(ids))
    miss += len({r["id"] for r in jl(ROOT / f"data/records/{t}/{sp}.jsonl")} - set(ids))
    student_like = re.match(r".*-(G|T|M)(-\w+)?-s\d$", m) or m.endswith("-base")
    for r in rows:
        if r.get("error"):
            continue
        if student_like and "mass" in (r.get("meta") or {}):
            mass_n += 1
            mass_low += r["meta"]["mass"] < 0.5
            scorer[r["meta"].get("scorer")] += 1
        if m in ("jev", "pplx_api"):
            tok[m] += r.get("input_tokens") or 0
            ndec[m] += 1
        if m in pp and sp == "test":
            pp[m][r["id"]] = r["pred"]
put("missing_ids", miss)
put("duplicate_ids", dup)
put("error_rows", err)
put("student_readouts", mass_n)
put("student_readouts_mass_lt_0_5", mass_low)
put("scorer_counts", dict(scorer))
put("api_input_tokens", dict(tok))
put("api_decisions", dict(ndec))
put("api_usd_total", {"jev": tok["jev"] * 0.042 / 1e6, "pplx_api": tok["pplx_api"] * 0.02 / 1e6})
put("api_usd_per_million_decisions", {"jev": tok["jev"] * 0.042 / ndec["jev"], "pplx_api": tok["pplx_api"] * 0.02 / ndec["pplx_api"]})
sh = set(pp["pplx"]) & set(pp["pplx_api"])
put("pplx_local_vs_api_test", [len(sh), float(np.mean([pp["pplx"][i] == pp["pplx_api"][i] for i in sh]))])
mod = sorted(p.name for p in RAW.iterdir() if p.is_dir())
calls = {t: [] for t in IN}
for f in RAW.glob("*/*/test.jsonl"):
    if re.match(r".*-(G|T|M)(-\w+)?-s\d$", f.parent.parent.name) and f.parent.name in IN:
        calls[f.parent.name] += [r["meta"]["calls"] for r in jl(f) if not r.get("error")]
put("readout_calls_mean_in_domain_students", {t: float(np.mean(v)) for t, v in calls.items()})
put("models", len(mod))
put("student_models", sum(bool(re.match(r".*-(G|T|M)(-\w+)?-s\d$", m)) for m in mod))
put("base_models", sum(m.endswith("-base") for m in mod))
runs = [json.loads(p.read_text()) for p in sorted((ROOT / "results/main/runs").glob("*.json"))]
tr = [r for r in runs if "steps" in r]
put("runs_files", len(runs))
put("trained_runs", len(tr))
put("steps_by_examples", sorted({(int(r["n_examples"]), int(r["steps"])) for r in tr}))
put("loss_last50_range", [min(r["loss_last50"] for r in tr), max(r["loss_last50"] for r in tr)])
put("loss_first50_range", [min(r["loss_first50"] for r in tr), max(r["loss_first50"] for r in tr)])
put("train_hours_total", sum(r["train_seconds"] for r in tr) / 3600)
put("train_hours_by_student", {s: sum(r["train_seconds"] for r in tr if r["run"].startswith(s + "-")) / 3600 for s in ("qwen0.8b", "qwen2b", "qwen4b", "gemmaE2b", "gemmaE4b")})
put("teacher_missing_total", sum(v for r in tr for k, v in r.items() if k.endswith("_teacher_missing") and v == v and v is not None))
put("arms_count", dict(Counter(re.match(r".*-(G|T|M)", r["run"]).group(1) for r in tr)))
put("runs_by_teacher", dict(Counter(("pplx" if "-pplx-" in r["run"] else "clef" if "-clef-" in r["run"] else "gold") for r in tr)))
lat = [r for f in sorted((ROOT / "results/main/latency").glob("*.jsonl")) for r in jl(f)]
put("latency_rows", len(lat))
put("latency_n", sorted({r["n"] for r in lat}))
SRC = (ROOT / "bp13/latency.py").read_text()
put("latency_prompts_definition", re.search(r"def prompts\(n: int\).*?return[^\n]*", SRC, re.S).group().replace("\n", " ")[:200])
put("cpu_hour_usd", float(re.search(r"CPU_HOUR_USD = ([\d.]+)", SRC).group(1)))
LG = ROOT / "logs"
ts = lambda f: re.findall(r"20\d\d-\d\d-\d\d \d\d:\d\d:\d\d", (LG / f).read_text(errors="ignore"))
spans = {}
for f in sorted(LG.iterdir()):
    t = ts(f.name)
    if t:
        spans[f.name] = [t[0], t[-1]]
put("log_spans", spans)
put("manifest_launch", re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", (ROOT / "results/main/run_start.txt").read_text()).group())
(OUT / "extras_facts.json").write_text(json.dumps(F, indent=1, default=str))

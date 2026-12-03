import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
IN = ["banking77", "bitext", "tw_sentiment", "tw_topic", "cfpb"]
HO = ["phrasebank", "fomc", "clinc150"]
TEACH = ["clef", "pplx"]
REFS = ["jev", "pplx_api", "clef", "clef_flash", "pplx", "modernbert"]
KEY = re.compile(r"^(?P<student>[a-zA-Z0-9.]+)-(?P<arm>G|T|M)(?:-(?P<teacher>clef|pplx))?-s(?P<seed>\d+)$")
rep = []


def say(s):
    print(s, flush=True)
    rep.append(s)


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def kind(m):
    mm = KEY.match(m)
    if mm:
        return dict(kind="student", student=mm["student"], arm=mm["arm"], teacher=mm["teacher"], seed=int(mm["seed"]))
    if m.endswith("-base"):
        return dict(kind="base", student=m[:-5], arm="base", teacher=None, seed=0)
    return dict(kind="reference", student=None, arm=None, teacher=None, seed=0)


REC = {}
for t in IN + HO:
    for sp in ("train", "val", "test", "pool"):
        p = ROOT / f"data/records/{t}/{sp}.jsonl"
        if p.exists():
            for r in jl(p):
                REC[(t, sp, r["id"])] = (r["gold"], r["options"])
D = {}
nerr = 0
for f in sorted((ROOT / "results/main/raw").glob("*/*/*.jsonl")):
    m, t, sp = f.parent.parent.name, f.parent.name, f.stem
    last = {}
    for o in jl(f):
        if o.get("error"):
            nerr += 1
        else:
            last[o["id"]] = o
    ids = sorted(last)
    y, P = [], []
    for i in ids:
        g, opts = REC[(t, sp, i)]
        y.append(opts.index(g))
        v = np.array([last[i]["probs"].get(o, 0.0) for o in opts], float)
        P.append(v / max(v.sum(), 1e-12))
    D[(m, t, sp)] = {"ids": ids, "y": np.array(y), "P": np.array(P)}
say(f"loaded {len(D)} prediction files, {sum(len(v['ids']) for v in D.values()):,} predictions, {nerr} error rows ({time.time() - T0:.0f} s)")


def ece15(P, y):
    c = P.max(1)
    ok = (P.argmax(1) == y).astype(float)
    o = np.argsort(c, kind="stable")
    n, q, r = len(o), len(o) // 15, len(o) % 15
    e, s = 0.0, 0
    for k in range(15):
        w = q + (k < r)
        b = o[s:s + w]
        s += w
        if w:
            e += w / n * abs(c[b].mean() - ok[b].mean())
    return e


def mf1(P, y):
    pr = P.argmax(1)
    f = []
    for c in sorted(set(y)):
        tp, fp, fn = np.sum((pr == c) & (y == c)), np.sum((pr == c) & (y != c)), np.sum((pr != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def nll_T(pairs, T):
    tot, n = 0.0, 0
    for P, y in pairs:
        L = np.log(np.clip(P, 1e-12, 1)) / T
        L -= L.max(1, keepdims=True)
        lse = np.log(np.exp(L).sum(1))
        tot += (lse - L[np.arange(len(y)), y]).sum()
        n += len(y)
    return tot / n


def fitT(pairs):
    if not pairs:
        return 1.0
    a, b = 0.05, 20.0
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll_T(pairs, c), nll_T(pairs, d)
    while b - a > 1e-7:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll_T(pairs, c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll_T(pairs, d)
    return (a + b) / 2


def scaleP(P, T):
    L = np.log(np.clip(P, 1e-12, 1)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def compare(name, mine, theirs, keys, tol=1e-9):
    m = mine.merge(theirs, on=keys, suffixes=("_v", "_p"), how="outer", indicator=True)
    unmatched = int((m._merge != "both").sum())
    cols = [c[:-2] for c in m.columns if c.endswith("_v") and c[:-2] + "_p" in m.columns]
    worst, bad = 0.0, 0
    for c in cols:
        a, b = m[c + "_v"], m[c + "_p"]
        if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)) or pd.api.types.is_bool_dtype(a) or pd.api.types.is_bool_dtype(b):
            bad += int((a.astype(str) != b.astype(str)).sum())
            continue
        nn = ~(a.isna() & b.isna())
        d = (a[nn].astype(float) - b[nn].astype(float)).abs()
        bad += int((d > tol * np.maximum(1, b[nn].abs())).sum() + d.isna().sum())
        worst = max(worst, float(d.max()) if len(d.dropna()) else 0.0)
    say(f"[{'OK  ' if bad == 0 and unmatched == 0 else 'FAIL'}] {name}: {len(m)} rows (unmatched {unmatched}), {len(cols)} cols, max |diff| {worst:.2e}, bad cells {bad}")
    return m


T_ = pd.read_csv
TAB = ROOT / "results/main/tables"
models = sorted({m for m, _, _ in D})
temps, rows = {}, []
for m in models:
    temps[m] = fitT([(v["P"], v["y"]) for (mm, t, sp), v in D.items() if mm == m and sp == "val"])
    for t in IN + HO:
        v = D.get((m, t, "test"))
        if v is None:
            continue
        rows.append({"model": m, **kind(m), "task": t, "in_domain": t in IN, "n": len(v["y"]), "accuracy": float((v["P"].argmax(1) == v["y"]).mean()),
                     "macro_f1": mf1(v["P"], v["y"]), "ece": ece15(v["P"], v["y"]), "ece_scaled": ece15(scaleP(v["P"], temps[m]), v["y"]), "temperature": temps[m]})
RES = pd.DataFrame(rows)
compare("results (accuracy, macro-F1, ECE)", RES[["model", "task", "n", "accuracy", "macro_f1", "ece"]], pd.read_csv(TAB / "results.csv")[["model", "task", "n", "accuracy", "macro_f1", "ece"]], ["model", "task"])
compare("results (temperature, own golden-section fit; tol 1e-4)", RES[["model", "task", "temperature", "ece_scaled"]], pd.read_csv(TAB / "results.csv")[["model", "task", "temperature", "ece_scaled"]], ["model", "task"], tol=1e-4)
tp = json.loads((TAB / "temperatures.json").read_text())
say(f"temperatures.json: {len(tp)} models, max |T diff| {max(abs(tp[m] - temps[m]) for m in tp):.1e}")
RES.to_csv(OUT / "results.csv", index=False)
(OUT / "temperatures.json").write_text(json.dumps(temps, indent=1))
st = RES[RES.kind == "student"].copy()
st["config"] = [f"{s}-{a}" + (f"-{t}" if a in ("T", "M") else "") for s, a, t in zip(st.student, st.arm, st.teacher)]
crow = []
for (cfg, dom), g in st.groupby(["config", "in_domain"]):
    seedacc = g.groupby("seed").accuracy.mean()
    crow.append({"config": cfg, "in_domain": dom, "accuracy_mean": seedacc.mean(), "accuracy_sd": seedacc.std(ddof=1), "n_seeds": len(seedacc),
                 "ece": g.ece.mean(), "ece_scaled": g.ece_scaled.mean()})
CFG = pd.DataFrame(crow)
compare("configs", CFG, pd.read_csv(TAB / "configs.csv")[["config", "in_domain", "accuracy_mean", "accuracy_sd", "n_seeds", "ece", "ece_scaled"]], ["config", "in_domain"], tol=1e-6)
CFG.to_csv(OUT / "configs.csv", index=False)
KC = {}
for m in models:
    k = kind(m)
    if k["kind"] == "student":
        KC.setdefault(f"{k['student']}-{k['arm']}" + (f"-{k['teacher']}" if k["arm"] in ("T", "M") else ""), []).append(m)


def icorr(ms, t):
    cols = [pd.Series((D[(m, t, "test")]["P"].argmax(1) == D[(m, t, "test")]["y"]).astype(float), index=D[(m, t, "test")]["ids"]) for m in ms if (m, t, "test") in D]
    return pd.concat(cols, axis=1).mean(axis=1) if cols else None


def boot(a, b, level=0.95):
    ix = a.index.intersection(b.index)
    d = a[ix].to_numpy() - b[ix].to_numpy()
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    q = (1 - level) / 2 * 100
    return d.mean(), np.percentile(bs, q), np.percentile(bs, 100 - q), len(ix)


ar = []
for st_ in ["gemmaE2b", "gemmaE4b", "qwen0.8b", "qwen2b", "qwen4b"]:
    for teacher in TEACH:
        for a, b in (("M", "G"), ("G", "T"), ("M", "T")):
            ka = KC.get(f"{st_}-{a}" + (f"-{teacher}" if a != "G" else ""))
            kb = KC.get(f"{st_}-{b}" + (f"-{teacher}" if b != "G" else ""))
            if not ka or not kb:
                continue
            for scope, tasks in (("in_domain", IN), ("held_out", HO)):
                A = pd.concat([icorr(ka, t) for t in tasks])
                B = pd.concat([icorr(kb, t) for t in tasks])
                d, lo, hi, n = boot(A, B)
                ar.append({"student": st_, "teacher": teacher, "a": a, "b": b, "scope": scope, "n_items": n, "diff": d, "lo": lo, "hi": hi})
AR = pd.DataFrame(ar)
compare("arms (bootstrap seed 0)", AR, pd.read_csv(TAB / "arms.csv"), ["student", "teacher", "a", "b", "scope"])
AR.to_csv(OUT / "arms.csv", index=False)
say(f"arms done ({time.time() - T0:.0f} s)")
fa = []
for qn, gn in (("qwen2b", "gemmaE2b"), ("qwen4b", "gemmaE4b")):
    for arm in ("G", "T-clef", "M-clef"):
        for scope, tasks in (("in_domain", IN), ("held_out", HO)):
            d, lo, hi, n = boot(pd.concat([icorr(KC[f"{qn}-{arm}"], t) for t in tasks]), pd.concat([icorr(KC[f"{gn}-{arm}"], t) for t in tasks]), level=0.90)
            fa.append({"qwen": qn, "gemma": gn, "arm": arm, "scope": scope, "n_items": n, "diff_qwen_minus_gemma": d, "lo90": lo, "hi90": hi,
                       "equivalent_within_2pp": bool(lo > -0.02 and hi < 0.02)})
FA = pd.DataFrame(fa)
compare("family (90% bootstrap, TOST 2 pp)", FA, pd.read_csv(TAB / "family.csv"), ["qwen", "arm", "scope"])
FA.to_csv(OUT / "family.csv", index=False)
best = CFG[CFG.in_domain].copy()
best["student"] = best.config.str.split("-").str[0]
best = best.sort_values("accuracy_mean", ascending=False).groupby("student").head(1).config.tolist()
vr = []
for cfg in best:
    for ref in REFS:
        for t in IN:
            a, b = icorr(KC[cfg], t), icorr([ref], t)
            if a is None or b is None:
                continue
            d, lo, hi, n = boot(a, b)
            vr.append({"config": cfg, "reference": ref, "task": t, "n": n, "student_acc": a.mean(), "ref_acc": b.mean(), "diff": d, "lo": lo, "hi": hi})
VR = pd.DataFrame(vr)
compare("vs_reference", VR, pd.read_csv(TAB / "vs_reference.csv"), ["config", "reference", "task"])
VR.to_csv(OUT / "vs_reference.csv", index=False)
say(f"vs_reference done ({time.time() - T0:.0f} s)")
rng = np.random.default_rng(0)
ov = []
for m in models:
    k = kind(m)
    if k["kind"] != "student":
        continue
    for teacher in ([k["teacher"]] if k["arm"] in ("T", "M") else TEACH):
        for t in IN:
            ds, dt = D.get((m, t, "test")), D.get((teacher, t, "test"))
            com = sorted(set(ds["ids"]) & set(dt["ids"]))
            js, jt = {i: n for n, i in enumerate(ds["ids"])}, {i: n for n, i in enumerate(dt["ids"])}
            es = np.array([ds["P"][js[i]].argmax() != ds["y"][js[i]] for i in com])
            et = np.array([dt["P"][jt[i]].argmax() != dt["y"][jt[i]] for i in com])
            if (es | et).sum() == 0 or es.sum() == 0:
                continue
            jac = (es & et).sum() / (es | et).sum()
            null = np.array([(lambda p: (p & et).sum() / max((p | et).sum(), 1))(rng.permutation(es)) for _ in range(1000)])
            ov.append({"model": m, "teacher": teacher, "task": t, "student_errors": int(es.sum()), "teacher_errors": int(et.sum()), "jaccard": jac,
                       "null_mean": null.mean(), "excess": jac - null.mean(), "p_perm": float((null >= jac).mean())})
OV = pd.DataFrame(ov)
p = OV.p_perm.to_numpy()
o = np.argsort(p)
adj, run_ = np.empty(len(p)), 0.0
for r_, i in enumerate(o):
    run_ = max(run_, min(1.0, (len(p) - r_) * p[i]))
    adj[i] = run_
OV["p_holm"] = adj
compare("overlap (Jaccard, permutation null, Holm)", OV, pd.read_csv(TAB / "overlap.csv").drop(columns=["student", "arm", "seed"]), ["model", "teacher", "task"])
OV.to_csv(OUT / "overlap.csv", index=False)
TT = pd.DataFrame([{"teacher": te, "task": t, "split": sp, "n": len(D[(te, t, sp)]["y"]),
                    "agreement_with_gold": float((D[(te, t, sp)]["P"].argmax(1) == D[(te, t, sp)]["y"]).mean())} for te in TEACH for t in IN for sp in ("train", "pool")])
compare("teachers", TT, pd.read_csv(TAB / "teachers.csv"), ["teacher", "task", "split"])
TT.to_csv(OUT / "teachers.csv", index=False)
LAT = pd.DataFrame([r for f in sorted((ROOT / "results/main/latency").glob("*.jsonl")) for r in jl(f)])
PRICE = {"cuda": 2.50, "cpu": 0.40}
LAT["usd_check"] = LAT.ms_per_decision / 1000 * LAT.device.map(PRICE) / 3600 * 1e6
say(f"[{'OK  ' if np.allclose(LAT.usd_check, LAT.usd_per_million) else 'FAIL'}] latency: {len(LAT)} rows; $ per million = seconds x hourly price (GPU 2.50, CPU 0.40)")
compare("latency (rows = table)", LAT.drop(columns=["usd_check"]), pd.read_csv(TAB / "latency.csv"), ["student", "device", "batch"])
LAT.to_csv(OUT / "latency.csv", index=False)
pd.to_pickle(D, OUT / "predictions.pkl")
say(f"done ({time.time() - T0:.0f} s)")
(OUT / "verify_report.txt").write_text("\n".join(rep) + "\n")

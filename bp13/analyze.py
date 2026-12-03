from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as S
from .config import BOOTSTRAP_N, HELD_OUT, IN_DOMAIN, TASKS, TEACHERS, TOST_MARGIN, records_path, results_dir
from .utils import get_logger, iter_jsonl, latest_ok, read_jsonl

log = get_logger("analyze")
RUN_RE = re.compile(r"^(?P<student>[a-zA-Z0-9.]+)-(?P<arm>G|T|M)(?:-(?P<teacher>clef|pplx))?-s(?P<seed>\d+)$")
REFERENCES = ["jev", "pplx_api", "clef", "clef_flash", "pplx", "modernbert"]


def parse_key(key: str) -> dict:
    m = RUN_RE.match(key)
    if m:
        return {"kind": "student", **m.groupdict(), "seed": int(m["seed"])}
    if key.endswith("-base"):
        return {"kind": "base", "student": key[:-5], "arm": "base", "teacher": None, "seed": 0}
    return {"kind": "reference", "student": None, "arm": None, "teacher": None, "seed": 0}


def load(run: str):
    raw = results_dir(run) / "raw"
    gold = {}
    for t in TASKS:
        for split in ("val", "test", "train", "pool"):
            p = records_path(t, split)
            if p.exists():
                for r in read_jsonl(p):
                    gold[(t, split, r["id"])] = (r["gold"], r["options"])
    data = {}
    for mdir in sorted(p for p in raw.iterdir() if p.is_dir()) if raw.exists() else []:
        for tdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            for f in tdir.glob("*.jsonl"):
                ok = latest_ok(f)
                rows = []
                for rid, r in ok.items():
                    g, opts = gold[(tdir.name, f.stem, rid)]
                    rows.append((rid, opts.index(g), [r["probs"].get(o, 0.0) for o in opts]))
                if rows:
                    rows.sort()
                    P = np.array([x[2] for x in rows], float)
                    P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
                    data[(mdir.name, tdir.name, f.stem)] = {"ids": [x[0] for x in rows], "y": np.array([x[1] for x in rows]),
                                                           "P": P}
    return data


def ece(P, y, n_bins=15):
    conf, correct = P.max(1), (P.argmax(1) == y).astype(float)
    order = np.argsort(conf, kind="stable")
    return float(sum(len(b) / len(y) * abs(conf[b].mean() - correct[b].mean()) for b in np.array_split(order, n_bins) if len(b)))


def macro_f1(P, y):
    from sklearn.metrics import f1_score
    return float(f1_score(y, P.argmax(1), average="macro", labels=sorted(set(y)), zero_division=0))


def fit_temperature(pairs) -> float:
    from scipy.optimize import minimize_scalar
    if not pairs:
        return 1.0

    def nll(T):
        tot, n = 0.0, 0
        for P, y in pairs:
            L = np.log(np.clip(P, 1e-12, 1)) / T
            L = L - L.max(1, keepdims=True)
            lp = L - np.log(np.exp(L).sum(1, keepdims=True))
            tot -= lp[np.arange(len(y)), y].sum()
            n += len(y)
        return tot / n
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def scale(P, T):
    L = np.log(np.clip(P, 1e-12, 1)) / T
    L = L - L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def results_table(data):
    models = sorted({m for m, _, _ in data})
    rows, temps = [], {}
    for m in models:
        T = fit_temperature([(d["P"], d["y"]) for (mm, t, s), d in data.items() if mm == m and s == "val"])
        temps[m] = T
        for t in TASKS:
            d = data.get((m, t, "test"))
            if d is None:
                continue
            Ps = scale(d["P"], T)
            rows.append({"model": m, **parse_key(m), "task": t, "in_domain": t in IN_DOMAIN, "n": len(d["y"]),
                         "accuracy": float((d["P"].argmax(1) == d["y"]).mean()), "macro_f1": macro_f1(d["P"], d["y"]),
                         "ece": ece(d["P"], d["y"]), "ece_scaled": ece(Ps, d["y"]), "temperature": T})
    return pd.DataFrame(rows), temps


def config_name(r) -> str:
    return f"{r['student']}-{r['arm']}" + (f"-{r['teacher']}" if r["arm"] in ("T", "M") else "")


def configs_table(res):
    st = res[res.kind == "student"].copy()
    if st.empty:
        return st
    st["config"] = st.apply(config_name, axis=1)
    per_seed = st.groupby(["config", "student", "arm", "teacher", "seed", "in_domain"], dropna=False).accuracy.mean().reset_index()
    out = per_seed.groupby(["config", "student", "arm", "teacher", "in_domain"], dropna=False).accuracy.agg(["mean", "std", "size"]).reset_index()
    ece_t = st.groupby(["config", "in_domain"]).agg(ece=("ece", "mean"), ece_scaled=("ece_scaled", "mean")).reset_index()
    return out.merge(ece_t, on=["config", "in_domain"]).rename(columns={"mean": "accuracy_mean", "std": "accuracy_sd", "size": "n_seeds"})


def item_correct(data, models, task) -> pd.Series | None:
    cols = []
    for m in models:
        d = data.get((m, task, "test"))
        if d is not None:
            cols.append(pd.Series((d["P"].argmax(1) == d["y"]).astype(float), index=d["ids"]))
    return pd.concat(cols, axis=1).mean(axis=1) if cols else None


def paired(a: pd.Series, b: pd.Series, n_boot, level=0.95):
    common = a.index.intersection(b.index)
    return S.bootstrap_diff_ci(a[common].to_numpy(), b[common].to_numpy(), n_boot=n_boot, level=level) + (len(common),)


def keys_by_config(data):
    out = {}
    for m in sorted({m for m, _, _ in data}):
        k = parse_key(m)
        if k["kind"] == "student":
            out.setdefault(config_name(k), []).append(m)
    return out


def arms_table(data, n_boot):
    kc = keys_by_config(data)
    rows = []
    for cfg in kc:
        st, arm, *rest = cfg.split("-")
        if arm != "G":
            continue
        for teacher in TEACHERS:
            for a, b in (("M", "G"), ("G", "T"), ("M", "T")):
                ka = kc.get(f"{st}-{a}" + (f"-{teacher}" if a != "G" else ""))
                kb = kc.get(f"{st}-{b}" + (f"-{teacher}" if b != "G" else ""))
                if not ka or not kb:
                    continue
                for scope, tasks in (("in_domain", IN_DOMAIN), ("held_out", HELD_OUT)):
                    sa = [item_correct(data, ka, t) for t in tasks]
                    sb = [item_correct(data, kb, t) for t in tasks]
                    pairs = [(x, y) for x, y in zip(sa, sb) if x is not None and y is not None]
                    if not pairs:
                        continue
                    A = pd.concat([p[0] for p in pairs]); B = pd.concat([p[1] for p in pairs])
                    d, lo, hi, n = paired(A, B, n_boot)
                    rows.append({"student": st, "teacher": teacher, "a": a, "b": b, "scope": scope, "n_items": n,
                                 "diff": d, "lo": lo, "hi": hi})
    return pd.DataFrame(rows).drop_duplicates(subset=["student", "teacher", "a", "b", "scope"]) if rows else pd.DataFrame()


def overlap_table(data, n_perm=1000):
    rng = np.random.default_rng(0)
    rows = []
    for m in sorted({m for m, _, _ in data}):
        k = parse_key(m)
        if k["kind"] != "student":
            continue
        teachers = [k["teacher"]] if k["arm"] in ("T", "M") else list(TEACHERS)
        for teacher in teachers:
            for t in IN_DOMAIN:
                ds, dt = data.get((m, t, "test")), data.get((teacher, t, "test"))
                if ds is None or dt is None:
                    continue
                common = sorted(set(ds["ids"]) & set(dt["ids"]))
                ix_s, ix_t = {i: j for j, i in enumerate(ds["ids"])}, {i: j for j, i in enumerate(dt["ids"])}
                es = np.array([ds["P"][ix_s[i]].argmax() != ds["y"][ix_s[i]] for i in common])
                et = np.array([dt["P"][ix_t[i]].argmax() != dt["y"][ix_t[i]] for i in common])
                union = (es | et).sum()
                if union == 0 or es.sum() == 0:
                    continue
                jac = (es & et).sum() / union
                null = []
                for _ in range(n_perm):
                    p = rng.permutation(es)
                    null.append((p & et).sum() / max((p | et).sum(), 1))
                null = np.array(null)
                rows.append({"model": m, "student": k["student"], "arm": k["arm"], "seed": k["seed"], "teacher": teacher,
                             "task": t, "student_errors": int(es.sum()), "teacher_errors": int(et.sum()), "jaccard": jac,
                             "null_mean": null.mean(), "excess": jac - null.mean(), "p_perm": float((null >= jac).mean())})
    d = pd.DataFrame(rows)
    if len(d):
        d["p_holm"] = S.holm(d.p_perm.tolist())
    return d


def family_table(data, n_boot):
    kc = keys_by_config(data)
    rows = []
    for q, g in (("qwen2b", "gemmaE2b"), ("qwen4b", "gemmaE4b")):
        for arm in ("G", "T-clef", "M-clef"):
            kq, kg = kc.get(f"{q}-{arm}"), kc.get(f"{g}-{arm}")
            if not kq or not kg:
                continue
            for scope, tasks in (("in_domain", IN_DOMAIN), ("held_out", HELD_OUT)):
                A = [item_correct(data, kq, t) for t in tasks]
                B = [item_correct(data, kg, t) for t in tasks]
                pairs = [(x, y) for x, y in zip(A, B) if x is not None and y is not None]
                if not pairs:
                    continue
                d, lo, hi, n = paired(pd.concat([p[0] for p in pairs]), pd.concat([p[1] for p in pairs]), n_boot, level=0.90)
                rows.append({"qwen": q, "gemma": g, "arm": arm, "scope": scope, "n_items": n, "diff_qwen_minus_gemma": d,
                             "lo90": lo, "hi90": hi, "equivalent_within_2pp": S.tost_equivalent(lo, hi, TOST_MARGIN)})
    return pd.DataFrame(rows)


def vs_reference(data, configs, n_boot):
    kc = keys_by_config(data)
    rows = []
    if configs is None or configs.empty:
        return pd.DataFrame()
    best = (configs[configs.in_domain].sort_values("accuracy_mean", ascending=False).groupby("student").head(1).config.tolist())
    for cfg in best:
        for ref in REFERENCES:
            for t in IN_DOMAIN:
                a, b = item_correct(data, kc[cfg], t), item_correct(data, [ref], t)
                if a is None or b is None:
                    continue
                d, lo, hi, n = paired(a, b, n_boot)
                rows.append({"config": cfg, "reference": ref, "task": t, "n": n, "student_acc": a.mean(), "ref_acc": b.mean(),
                             "diff": d, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def teachers_table(data):
    rows = []
    for teacher in TEACHERS:
        for t in IN_DOMAIN:
            for split in ("train", "pool"):
                d = data.get((teacher, t, split))
                if d is not None:
                    rows.append({"teacher": teacher, "task": t, "split": split, "n": len(d["y"]),
                                 "agreement_with_gold": float((d["P"].argmax(1) == d["y"]).mean())})
    return pd.DataFrame(rows)


def latency_table(run):
    rows = []
    for f in (results_dir(run) / "latency").glob("*.jsonl"):
        rows += list(iter_jsonl(f))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_N)
    args = ap.parse_args()
    out_t, out_f = results_dir(args.run_name) / "tables", results_dir(args.run_name) / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    data = load(args.run_name)
    if not data:
        log.warning("no predictions")
        return
    res, temps = results_table(data)
    cfg = configs_table(res)
    tables = {"results": res, "configs": cfg, "vs_reference": vs_reference(data, cfg, args.n_boot),
              "arms": arms_table(data, args.n_boot), "overlap": overlap_table(data),
              "family": family_table(data, args.n_boot), "latency": latency_table(args.run_name),
              "teachers": teachers_table(data)}
    for name, t in tables.items():
        t.to_csv(out_t / f"{name}.csv", index=False)
    (out_t / "temperatures.json").write_text(json.dumps(temps, indent=1))
    runs = [json.loads(p.read_text()) for p in (results_dir(args.run_name) / "runs").glob("*.json")]
    pd.DataFrame(runs).to_csv(out_t / "runs.csv", index=False)
    log.info("tables written to %s", out_t)
    make_figures(tables, out_f)


def make_figures(tables, out_f: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = tables["configs"]
    if len(c):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, scope in zip(axes, (True, False)):
            g = c[c.in_domain == scope].sort_values("config")
            ax.bar(g.config, g.accuracy_mean, yerr=g.accuracy_sd.fillna(0))
            ax.set_title("in-domain" if scope else "held-out"); ax.tick_params(axis="x", rotation=90, labelsize=6)
        axes[0].set_ylabel("accuracy (mean over tasks, seeds)"); fig.tight_layout()
        fig.savefig(out_f / "configs.png", dpi=200); plt.close(fig)
    lat = tables["latency"]
    if len(lat):
        fig, ax = plt.subplots(figsize=(6, 4))
        for (dev, bs), g in lat.groupby(["device", "batch"]):
            ax.plot(g.student, g.ms_per_decision, marker="o", label=f"{dev} batch {bs}")
        ax.set_yscale("log"); ax.set_ylabel("ms per decision"); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(out_f / "latency.png", dpi=200); plt.close(fig)
    log.info("figures written to %s", out_f)


if __name__ == "__main__":
    main()

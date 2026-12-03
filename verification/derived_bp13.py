import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, RC = Path(sys.argv[1]), Path(sys.argv[2])
F = {}
IN = ["banking77", "bitext", "tw_sentiment", "tw_topic", "cfpb"]
HO = ["phrasebank", "fomc", "clinc150"]
STU = ["qwen0.8b", "qwen2b", "qwen4b", "gemmaE2b", "gemmaE4b"]
REFS = ["clef", "clef_flash", "pplx", "pplx_api", "jev", "modernbert"]


def put(k, v):
    F[k] = v
    print(f"{k}: {str(v)[:420]}", flush=True)


def js(o):
    if isinstance(o, dict):
        return {("/".join(map(str, k)) if isinstance(k, tuple) else str(k)): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [js(v) for v in o]
    return o.item() if hasattr(o, "item") else o


R = pd.read_csv(RC / "results.csv")
C = pd.read_csv(RC / "configs.csv")
A = pd.read_csv(RC / "arms.csv")
O = pd.read_csv(RC / "overlap.csv")
FA = pd.read_csv(RC / "family.csv")
VR = pd.read_csv(RC / "vs_reference.csv")
TT = pd.read_csv(RC / "teachers.csv")
L = pd.read_csv(RC / "latency.csv")
acc = R.pivot_table(index="model", columns="task", values="accuracy")
C["student"] = C.config.str.split("-").str[0]
C["arm"] = C.config.str.split("-").str[1]
cin, cho = C[C.in_domain].set_index("config"), C[~C.in_domain].set_index("config")
ref_in = {m: acc.loc[m, IN].mean() for m in REFS + [f"{s}-base" for s in STU]}
ref_ho = {m: acc.loc[m, HO].mean() for m in REFS + [f"{s}-base" for s in STU] if m != "modernbert"}
put("ref_in_domain_mean", ref_in)
put("ref_held_out_mean", ref_ho)
put("ref_in_domain_excl_cfpb", {m: acc.loc[m, [t for t in IN if t != "cfpb"]].mean() for m in REFS})
put("acc_by_task_refs", acc.loc[REFS + [f"{s}-base" for s in STU]].to_dict("index"))
g = cin[cin.arm == "G"]
put("gold_in_domain", g.accuracy_mean.to_dict())
put("gold_in_domain_sd", g.accuracy_sd.to_dict())
put("gold_in_domain_range", [g.accuracy_mean.min(), g.accuracy_mean.max()])
put("all_configs_in_domain_range", [cin.accuracy_mean.min(), cin.accuracy_mean.max()])
put("all_configs_held_out_range", [cho.accuracy_mean.min(), cho.accuracy_mean.max()])
put("gold_held_out", cho[cho.arm == "G"].accuracy_mean.to_dict())
put("base_gain_held_out_gold", {s: cho.loc[f"{s}-G", "accuracy_mean"] - ref_ho[f"{s}-base"] for s in STU})
put("base_gain_in_domain_gold", {s: cin.loc[f"{s}-G", "accuracy_mean"] - ref_in[f"{s}-base"] for s in STU})
st = R[R.kind == "student"].copy()
st["config"] = [f"{s}-{a}" + (f"-{t}" if a in ("T", "M") else "") for s, a, t in zip(st.student, st.arm, st.teacher)]
pt = st.groupby(["config", "task"]).accuracy.mean().unstack()
put("config_task_acc", pt.to_dict("index"))
gcfg = [f"{s}-G" for s in STU]
put("gold_task_ranges", {t: [pt.loc[gcfg, t].min(), pt.loc[gcfg, t].max()] for t in IN + HO})
best = sorted(VR.config.unique())
put("best_configs", best)
vr = VR.copy()
vr["sig"] = np.where(vr.lo > 0, "student", np.where(vr.hi < 0, "reference", "ns"))
put("vs_reference_summary", vr.groupby(["reference", "sig"]).size().unstack(fill_value=0).to_dict("index"))
put("vs_reference_ref_wins", vr[vr.sig == "reference"][["config", "reference", "task", "diff"]].values.tolist())
put("vs_reference_ns", vr[vr.sig == "ns"][["config", "reference", "task", "diff"]].values.tolist())
for (a, b) in (("M", "G"), ("G", "T"), ("M", "T")):
    x = A[(A.a == a) & (A.b == b)]
    for sc in ("in_domain", "held_out"):
        y = x[x.scope == sc]
        put(f"arms_{a}{b}_{sc}", {"range": [y["diff"].min(), y["diff"].max()], "sig_pos": int((y.lo > 0).sum()), "sig_neg": int((y.hi < 0).sum()), "n": len(y),
                                  "rows": y[["student", "teacher", "diff", "lo", "hi"]].values.tolist()})
put("teacher_only_in_domain", {c: cin.loc[c, "accuracy_mean"] for c in cin.index if "-T-" in c})
put("teacher_in_domain", {t: ref_in[t] for t in ("clef", "pplx")})
tw = TT.assign(k=TT.agreement_with_gold * TT.n).groupby("teacher").agg(k=("k", "sum"), n=("n", "sum"))
put("teacher_agreement_overall", (tw.k / tw.n).to_dict())
put("teacher_agreement_range", {t: [TT[TT.teacher == t].agreement_with_gold.min(), TT[TT.teacher == t].agreement_with_gold.max()] for t in ("clef", "pplx")})
put("teacher_agreement_by_task", TT.groupby(["teacher", "task"]).apply(lambda d: (d.agreement_with_gold * d.n).sum() / d.n.sum()).unstack().to_dict("index"))
O["arm"] = O.model.str.extract(r"-(G|T|M)")[0]
og = O.groupby(["arm", "teacher"]).agg(jac=("jaccard", "mean"), null=("null_mean", "mean"), n=("jaccard", "size"), sig=("p_holm", lambda x: int((x < 0.05).sum())))
put("overlap_by_arm_teacher", og.to_dict("index"))
put("overlap_null_group_range", [og.null.min(), og.null.max()])
ns = O[O.p_holm >= 0.05]
put("overlap_nonsig", {"n": len(ns), "tasks": sorted(ns.task.unique()), "arms": dict(Counter(ns.arm)), "student_errors_range": [int(ns.student_errors.min()), int(ns.student_errors.max())]})
put("overlap_rows", len(O))
put("overlap_T_all_sig", bool((O[O.arm == "T"].p_holm < 0.05).all()))
put("overlap_by_arm_task", O.groupby(["arm", "task"]).jaccard.mean().unstack().to_dict("index"))
put("family", FA.to_dict("records"))
fi = FA[FA.scope == "in_domain"]
put("family_in_domain_absmax", float(fi.diff_qwen_minus_gemma.abs().max()))
fh = FA[FA.scope == "held_out"]
put("family_held_out_gemma_better", {"n_sig": int((fh.hi90 < 0).sum()), "range": [float(-fh[fh.hi90 < 0].diff_qwen_minus_gemma.max()), float(-fh[fh.hi90 < 0].diff_qwen_minus_gemma.min())]})
for arm in ("G", "M", "T"):
    for dom, cc in (("in", cin), ("ho", cho)):
        x = cc[cc.arm == arm]
        put(f"ece_{arm}_{dom}", {"raw": [x.ece.min(), x.ece.max()], "scaled": [x.ece_scaled.min(), x.ece_scaled.max()]})
put("ece_scaled_worse_held_out", sorted(cho[cho.ece_scaled > cho.ece].index.tolist()))
put("ece_scaled_worse_in_domain", sorted(cin[cin.ece_scaled > cin.ece].index.tolist()))
temps = json.loads((RC / "temperatures.json").read_text())
put("temperature_ranges", {"G": [min(v for k, v in temps.items() if "-G-" in k), max(v for k, v in temps.items() if "-G-" in k)],
                           "M": [min(v for k, v in temps.items() if "-M-" in k), max(v for k, v in temps.items() if "-M-" in k)],
                           "T": [min(v for k, v in temps.items() if "-T-" in k), max(v for k, v in temps.items() if "-T-" in k)],
                           "base": [min(v for k, v in temps.items() if k.endswith("-base")), max(v for k, v in temps.items() if k.endswith("-base"))]})
ece = R.pivot_table(index="model", columns="task", values="ece")
put("ref_ece_in_domain_mean", {m: ece.loc[m, IN].mean() for m in REFS})
D = pd.read_pickle(RC / "predictions.pkl")
mb = D[("modernbert", "cfpb", "test")]
pr = mb["P"].argmax(1)
put("modernbert_cfpb", {"acc": float((pr == mb["y"]).mean()), "majority_share_gold": float(np.bincount(mb["y"]).max() / len(mb["y"])),
                        "top_pred_share": float(np.bincount(pr).max() / len(pr)), "n_distinct_pred": int(len(set(pr)))})
put("latency", L.to_dict("records"))
lg1, lg32, lc = L[(L.device == "cuda") & (L.batch == 1)], L[(L.device == "cuda") & (L.batch == 32)], L[L.device == "cpu"]
put("lat_gpu_b1", [lg1.ms_per_decision.min(), lg1.ms_per_decision.max()])
put("lat_gpu_b32", [lg32.ms_per_decision.min(), lg32.ms_per_decision.max()])
put("lat_cpu", [lc.ms_per_decision.min(), lc.ms_per_decision.max()])
put("usd_gpu_b1", [lg1.usd_per_million.min(), lg1.usd_per_million.max()])
put("usd_gpu_b32", [lg32.usd_per_million.min(), lg32.usd_per_million.max()])
put("usd_cpu", [lc.usd_per_million.min(), lc.usd_per_million.max()])
put("fastest_gpu", lg1.sort_values("ms_per_decision").student.iloc[0])
(RC / "derived_facts.json").write_text(json.dumps(js(F), indent=1, default=str))

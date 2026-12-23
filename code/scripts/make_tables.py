"""Generates every LaTeX results table of the manuscript from the raw CSV/JSON outputs.
No number in the paper's result tables is typed by hand. Usage: python scripts/make_tables.py OUTDIR"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper_tables"
os.makedirs(OUT, exist_ok=True)
DOM = ["TPC-DI", "ChEMBL", "OpenData"]
DOMLBL = {"TPC-DI": "TPC-DI (dev)", "ChEMBL": "ChEMBL", "OpenData": "OpenData"}
MLBL = {"ours_evid": "Evidence score (Eq.~1)", "serial": "Name+values embedding", "name": "Name embedding",
        "valentine_coma": "COMA", "valentine_simflood": "Similarity Flooding", "valentine_jaccard": "Jaccard--Levenshtein"}


def pfmt(p):
    if p is None or np.isnan(p): return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, s):
    open(os.path.join(OUT, name), "w").write(s)
    print("wrote", name)


def paired(a_df, b_df, keys, col="f1"):
    m = a_df.merge(b_df, on=keys, suffixes=("_a", "_b"))
    d = m[f"{col}_a"] - m[f"{col}_b"]
    try:
        p = wilcoxon(m[f"{col}_a"], m[f"{col}_b"]).pvalue if (d != 0).any() else np.nan
    except ValueError:
        p = np.nan
    return float(d.mean()), p, len(m)


# ---------- Table: base scorers, network vs pairwise ----------
def t_network():
    fs = glob.glob("results/network/test_*_all.csv")
    df = pd.concat(pd.read_csv(f) for f in fs)
    methods = [m for m in MLBL if m in set(df.method)]
    lines = [r"\begin{tabular}{l" + "rrr" * len(DOM) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DOMLBL[d]}}}" for d in DOM) + r"\\",
             " ".join(rf"\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(DOM))),
             "Base scorer & " + " & ".join(["pair & net & $p$"] * len(DOM)) + r"\\", r"\midrule"]
    viol = []
    for m in methods:
        cells = []
        for d in DOM:
            g = df[(df.method == m) & (df.domain == d)]
            a = g[g.decision == "network"][["k", "seed", "f1"]]; b = g[g.decision == "pairwise"][["k", "seed", "f1"]]
            delta, p, n = paired(a, b, ["k", "seed"])
            fa, fb = a.f1.mean(), b.f1.mean()
            bold_a, bold_b = (fa > fb and p < 0.05), (fb > fa and p < 0.05)
            cells += [(r"\textbf{%.3f}" if bold_b else "%.3f") % fb, (r"\textbf{%.3f}" if bold_a else "%.3f") % fa, pfmt(p)]
            viol.append(dict(method=m, domain=d, pairwise=g[g.decision == "pairwise"].violations.mean(),
                             network=g[g.decision == "network"].violations.mean()))
        lines.append(MLBL[m] + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_network.tex", "\n".join(lines))
    v = pd.DataFrame(viol)
    write("val_violations.tex", "%% mean transitivity violations of pairwise decisions per (method,domain)\n" +
          v.to_string())
    return df


# ---------- Table: simulated oracle, hard vs soft ----------
def t_sim():
    base = [f for f in glob.glob("results/agent_sim2/sim2_ours_evid_all_*.csv") if not f.endswith(("_noprop.csv", "_k10.csv"))]
    df = pd.concat(pd.read_csv(f) for f in base)
    npf = glob.glob("results/agent_sim2/sim2_ours_evid_all_*_noprop.csv")
    if npf:  # corrected no-propagation ablation replaces the old (buggy) rows
        df = pd.concat([df[df.config != "soft/network/no-propagation"]] + [pd.read_csv(f) for f in npf])
    else:
        df = df[df.config != "soft/network/no-propagation"]
    for f in glob.glob("results/agent_sim2/sim2_ours_evid_all_*_k10.csv"):
        k10 = pd.read_csv(f)
        df = pd.concat([df[~((df.domain.isin(k10.domain.unique())) & (df.k == 10) & df.config.isin(k10.config.unique()))], k10])
    df = df[df.k == 5] if "--k5" in sys.argv else df
    cfgs = ["hard/network", "soft/network", "soft/network/no-selfcorrect", "soft/network/no-propagation",
            "soft/margin", "soft/random", "soft/topscore", "soft/network/sticky"]
    budgets = sorted(df.budget.unique())
    out = []
    for p in [0.0, 0.1, 0.2]:
        lines = [r"\begin{tabular}{ll" + "r" * len(budgets) + "}", r"\toprule",
                 "Domain & Configuration & " + " & ".join(f"$B$={b}" for b in budgets) + r"\\", r"\midrule"]
        for d in DOM:
            g = df[(df.domain == d) & (df.p_err == p)]
            if g.empty: continue
            nets = g.groupby(["k", "seed"]).ngroups
            for i, c in enumerate(cfgs):
                h = g[g.config == c]
                if h.empty: continue
                vals = [h[h.budget == b].f1.mean() for b in budgets]
                lab = (rf"\multirow{{{len(cfgs)}}}{{*}}{{{DOMLBL[d]} ({nets})}}" if i == 0 else "")
                lines.append(lab + " & " + c.replace("/", " / ") + " & " + " & ".join("%.3f" % v for v in vals) + r"\\")
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}")
        write(f"tab_sim_p{int(p*100)}.tex", "\n".join(lines))
    # significance: soft/network vs others at B=100, p=0.1 and 0.2
    rows = []
    for p in [0.1, 0.2]:
        for d in DOM:
            g = df[(df.domain == d) & (df.p_err == p) & (df.budget == 100)]
            a = g[g.config == "soft/network"][["k", "seed", "f1"]]
            for c in ["hard/network", "soft/margin", "soft/random", "soft/topscore", "soft/network/no-propagation"]:
                b = g[g.config == c][["k", "seed", "f1"]]
                if a.empty or b.empty: continue
                delta, pv, n = paired(a, b, ["k", "seed"])
                rows.append(dict(p_err=p, domain=d, vs=c, delta=round(delta, 4), p=pv, n=n))
    write("sim_tests.txt", pd.DataFrame(rows).to_string())
    return df


# ---------- Table: GDC base ----------
def t_gdc():
    fs = glob.glob("results/gdc/gdc_results_*.csv")
    df = pd.concat(pd.read_csv(f) for f in fs)
    t = df.groupby(["method", "decision"])[["rr", "hit1", "hit3", "hit5"]].mean()
    lab = {"ours_evid": "Evidence score", "serial": "Name+values emb.", "name": "Name emb.",
           "magneto_zs_bp": "Magneto (zero-shot + bipartite)", "magneto_zs": "Magneto (zero-shot)"}
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Scorer & Decision & MRR & H@1 & H@3 & H@5\\", r"\midrule"]
    for (m, dcs), r in t.iterrows():
        lines.append(f"{lab.get(m, m)} & {dcs} & " + " & ".join("%.3f" % r[c] for c in ["rr", "hit1", "hit3", "hit5"]) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_gdc.tex", "\n".join(lines))
    try:
        a = df[(df.method == "ours_evid") & (df.decision == "network")].sort_values(["study", "column"]).rr.values
        b = df[(df.method == "ours_evid") & (df.decision == "pairwise")].sort_values(["study", "column"]).rr.values
        write("gdc_test.txt", f"ours_evid network-pairwise MRR delta {np.mean(a-b):.4f} wilcoxon p {wilcoxon(a, b).pvalue:.4f} n {len(a)}")
    except Exception as e:
        write("gdc_test.txt", str(e))


# ---------- Table: GDC agent (simulated + LLM) ----------
def t_gdc_agent():
    rows = []
    for f in glob.glob("results/gdc/gdc_agent_*.csv"):
        rows.append(pd.read_csv(f))
    if not rows: return
    df = pd.concat(rows)
    if "p_err" not in df: df["p_err"] = np.nan
    df["verifier"] = np.where(df.oracle == "sim", "sim $p$=" + df.p_err.astype(str),
                              df.oracle.str.replace("qwen2.5-", "Qwen2.5-").str.replace("-instruct-q4_k_m", " (LLM)"))
    t = df.groupby(["verifier", "policy", "frac"]).hit1.mean().unstack()
    fr = list(t.columns)
    lines = [r"\begin{tabular}{ll" + "r" * len(fr) + "}", r"\toprule",
             "Verifier & Policy & " + " & ".join(f"{int(round(100*f))}\\%" for f in fr) + r"\\", r"\midrule"]
    for (v, pol), r in t.iterrows():
        lines.append(f"{v} & {pol} & " + " & ".join("--" if np.isnan(r[f]) else "%.3f" % r[f] for f in fr) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_gdc_agent.tex", "\n".join(lines))


# ---------- Table: real LLM on Valentine-MS ----------
def t_llm():
    fs = glob.glob("results/agent_llm/test_*.csv")
    if not fs: return
    allf = pd.concat(pd.read_csv(f).assign(_model=os.path.basename(f)[5:].split("_")[0]) for f in fs)
    allf = allf.drop_duplicates(subset=["_model", "domain", "k", "seed", "budget", "config"], keep="last")
    for model, df in allf.groupby("_model"):
        tag = model
        budgets = sorted(b for b in df.budget.unique())
        base = df[df.config == "no-LLM network"]
        cfgs = [c for c in df.config.unique() if c != "no-LLM network" and not c.startswith("LLM-only")]
        lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
                 r"Domain & Configuration & $B$ & F1 & $\Delta$ vs no-LLM & $p$ & wrong verdicts\\", r"\midrule"]
        for d in [x for x in DOM if x in set(df.domain)]:
            b0 = base[base.domain == d][["k", "seed", "f1"]]
            lines.append(f"{DOMLBL[d]} & no-LLM network & 0 & {b0.f1.mean():.3f} & -- & -- & --\\\\")
            for B in [b for b in budgets if b > 0]:
                for c in cfgs:
                    g = df[(df.domain == d) & (df.config == c) & (df.budget == B)]
                    if g.empty: continue
                    delta, p, n = paired(g[["k", "seed", "f1"]], b0, ["k", "seed"])
                    wr = (g.llm_wrong / g.calls.clip(lower=1)).mean()
                    lines.append(f" & {c.replace('/', ' / ')} & {B} & {g.f1.mean():.3f} & {delta:+.3f} & {pfmt(p)} & {wr:.2f}\\\\")
            lo = df[(df.domain == d) & df.config.str.startswith("LLM-only")]
            if not lo.empty:
                lines.append(f" & LLM-only (all candidates) & {lo.calls.mean():.0f} & {lo.f1.mean():.3f} & -- & -- & --\\\\")
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}")
        write(f"tab_llm_{tag}.tex", "\n".join(lines))


if __name__ == "__main__":
    t_network(); t_sim(); t_gdc(); t_gdc_agent(); t_llm()
    for f in glob.glob("results/agent_llm/dev_*.json"):
        write("llm_dev_" + os.path.basename(f), open(f).read())


def t_llm_dev():
    """Verifier error rates on DEV: balanced random sample vs pairs selected by each policy (on-policy)."""
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Model & Pairs & $n$ & pos/neg & FPR & FNR\\", r"\midrule"]
    lab = {"qwen2.5-3b-instruct-q4_k_m": "Qwen2.5-3B", "qwen2.5-7b-instruct-q4_k_m": "Qwen2.5-7B",
           "qwen2.5-14b-instruct-q4_k_m_v2": "Qwen2.5-14B, strict prompt"}
    for m in lab:
        f = f"results/agent_llm/dev_{m}.json"
        if not os.path.exists(f) and not os.path.exists(f"results/agent_llm/devpolicy_{m}.json"): continue
        if os.path.exists(f):
            d = json.load(open(f)); df = pd.read_csv(f"results/agent_llm/dev_{m}.csv")
            lines.append(f"{lab[m]} & random (balanced) & {d['n']} & {int(df.gold.sum())}/{int((~df.gold).sum())} & {d['fpr']:.2f} & {d['fnr']:.2f}\\\\")
        else:
            lines.append(f"{lab[m]} & random (balanced) & \\multicolumn{{4}}{{c}}{{not run}}\\\\")
        fp = f"results/agent_llm/devpolicy_{m}.json"
        if os.path.exists(fp):
            for pol, r in json.load(open(fp)).items():
                if pol.startswith("_"): continue
                fpr = r["fp"] / r["neg"] if r["neg"] else float("nan"); fnr = r["fn"] / r["pos"] if r["pos"] else float("nan")
                c = lambda x: "--" if np.isnan(x) else f"{x:.2f}"
                lines.append(f" & selected by {pol} & {r['n']} & {r['pos']}/{r['neg']} & {c(fpr)} & {c(fnr)}\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}")
    write("tab_llm_dev.tex", "\n".join(lines))


def t_calib():
    """Calibration (Brier, ECE) and dev-chosen abstention bands on candidate correspondences."""
    f = "results/calibration/calib_abstain.csv"
    if not os.path.exists(f): return
    df = pd.read_csv(f).set_index("domain"); thr = json.load(open("results/calibration/abstain_thresholds_dev.json"))
    L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{Raw score} & \multicolumn{2}{c}{Calibrated} & \multicolumn{2}{c}{Abstain band (dev target)}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"Domain & Cand. & Brier & ECE & Brier & ECE & Coverage & Auto-acc.\\", r"\midrule"]
    for t in ["0.95", "0.9"]:
        L.append(r"\multicolumn{8}{l}{\emph{Band [%.2f, %.2f], target auto-accuracy %s on dev}}\\" % (thr[t]["lo"], thr[t]["hi"], t))
        for d in DOM:
            r = df.loc[d]
            L.append(f"{DOMLBL[d]} & {int(r.n):,} & {r.brier_raw:.3f} & {r.ece_raw:.3f} & {r.brier_cal:.3f} & {r.ece_cal:.3f} & "
                     f"{r['coverage@'+t]:.3f} & {r['auto_acc@'+t]:.3f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_calib.tex", "\n".join(L))


def t_select():
    """Verifier selection on the fixed DEV hard set (pairs chosen by the network policy)."""
    lab = {"qwen2.5-7b-instruct-q4_k_m": "Qwen2.5-7B (Q4)", "qwen2.5-14b-instruct-q4_k_m": "Qwen2.5-14B (Q4)",
           "qwen3.5-9b-q8_0": "Qwen3.5-9B (Q8)", "qwen3.6-35b-a3b-ud-iq3_s": "Qwen3.6-35B-A3B (IQ3)",
           "gemma-4-26b-a4b-it-ud-iq4_xs": "Gemma-4-26B-A4B (IQ4)", "claude-sonnet-5-6": "Claude Sonnet 5.6 (API)"}
    plab = {"v1": "original", "v2": "strict"}
    L = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Model & Prompt & FP/neg & FN/pos & No answer & Accuracy\\", r"\midrule"]
    for m in lab:
        for pr in plab:
            f = f"results/agent_llm/evalset_{m}_{pr}.json"
            if not os.path.exists(f): continue
            d = json.load(open(f))
            noans = d["n"] - round(d["acc"] * d["n"]) - d["fp"] - d["fn"]   # neither match nor no-match returned
            L.append(f"{lab[m]} & {plab[pr]} & {d['fp']}/{d['neg']} & {d['fn']}/{d['pos']} & {noans} & {d['acc']:.3f}" + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_select.tex", "\n".join(L))


if __name__ == "__main__":
    t_llm_dev(); t_calib(); t_select()

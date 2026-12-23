"""Builds results/INTERIM_RESULTS.md directly from the CSV outputs (no hand-typed numbers)."""
import glob, pandas as pd, numpy as np, json
from scipy.stats import wilcoxon
out = ["# Interim results (auto-generated from results/*.csv)", "",
       "All numbers below come from executed code. Simulated-oracle rows are simulations, NOT LLM results.", ""]
# 1. network vs pairwise, Valentine-MS
for pool in ["all", "noisy"]:
    fs = glob.glob(f"results/network/test_*_{pool}.csv")
    if not fs: continue
    df = pd.concat(pd.read_csv(f) for f in fs)
    t = df.groupby(["method", "domain", "decision"]).f1.agg(["mean", "std"]).round(3)
    out += [f"## Valentine-MS, pool={pool}: link F1 (mean ± std over k∈{{3,5,10}} × 5 seeds; τ tuned on TPC-DI)", "",
            t.unstack("decision").to_markdown(), ""]
    rows = []
    for (m, d), g in df.groupby(["method", "domain"]):
        a = g[g.decision == "network"].sort_values(["k", "seed"]).f1.values
        b = g[g.decision == "pairwise"].sort_values(["k", "seed"]).f1.values
        try: pv = wilcoxon(a, b).pvalue
        except ValueError: pv = np.nan
        rows.append(dict(method=m, domain=d, delta_f1=round(float(np.mean(a - b)), 4), wilcoxon_p=pv))
    out += ["Paired Wilcoxon (network − pairwise, 15 networks per cell):", "", pd.DataFrame(rows).to_markdown(index=False), ""]
# 2. GDC
fs = glob.glob("results/gdc/gdc_results_*.csv")
if fs:
    df = pd.concat(pd.read_csv(f) for f in fs)
    out += ["## GDC (167 labelled source columns → 736 GDC attributes)", "",
            df.groupby(["method", "decision"])[["rr", "hit1", "hit3", "hit5"]].mean().round(3).to_markdown(), ""]
# 3. simulated oracle
fs = glob.glob("results/agent_sim2/sim2_*.csv")
if fs:
    df = pd.concat(pd.read_csv(f) for f in fs)
    for p in sorted(df.p_err.unique()):
        t = df[df.p_err == p].pivot_table(index=["domain", "config"], columns="budget", values="f1", aggfunc="mean").round(3)
        out += [f"## SIMULATED oracle, error rate {p}: link F1 vs number of verifier calls (k∈{{5,10}}, 5 seeds)", "", t.to_markdown(), ""]
f = "results/gdc/gdc_agent_sim.csv"
try:
    df = pd.read_csv(f)
    out += ["## GDC, SIMULATED reranker: Hit@1 vs fraction of columns sent to the verifier", "",
            df.groupby(["p_err", "policy", "frac"]).hit1.mean().unstack().round(3).to_markdown(), ""]
except FileNotFoundError:
    pass
open("results/INTERIM_RESULTS.md", "w").write("\n".join(out))
print("\n".join(out)[:3000])

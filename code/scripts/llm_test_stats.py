"""Paired tests for the real-LLM test runs: each configuration vs the no-LLM network and soft vs hard,
per domain and pooled over both test domains (Wilcoxon signed-rank over networks)."""
import sys, json
import pandas as pd
from scipy.stats import wilcoxon
mid = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct-q4_k_m_v2"
df = pd.read_csv(f"results/agent_llm/test_{mid}.csv"); out = {}
for d in ["ChEMBL", "OpenData", "pooled"]:
    g = df if d == "pooled" else df[df.domain == d]
    p = g.pivot_table(index=["domain", "k", "seed"], columns=["config", "budget"], values="f1")
    b = p[("no-LLM network", 0)]; r = {"n_networks": len(p), "no_llm_f1": b.mean()}
    def cmp(x, y):
        dd = x - y
        return {"mean_a": x.mean(), "delta": dd.mean(), "better": int((dd > 0).sum()), "worse": int((dd < 0).sum()),
                "p": float(wilcoxon(x, y).pvalue) if (dd != 0).any() else None}
    for B in sorted(g.budget.unique()):
        if B == 0: continue
        for c in ["soft/network", "hard/network"]:
            r[f"{c}@{B} vs no-LLM"] = cmp(p[(c, B)], b)
        r[f"soft-vs-hard@{B}"] = cmp(p[("soft/network", B)], p[("hard/network", B)])
    out[d] = r
json.dump(out, open(f"results/agent_llm/test_stats_{mid}.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))

"""GDC agent experiment: budgeted LLM reranking of top-K GDC candidates for source columns.
Policies decide WHICH columns get an LLM call (budget = fraction of the 167 labelled columns):
  all       : every column (Magneto-style LLM rerank; cost upper bound)
  margin    : smallest top1-top2 score margin first
  network   : margin + cluster disagreement, weighted by cluster size; a verdict is propagated to
              cluster-mates (other studies' columns clustered with it) whose top-K contains the chosen
              attribute and that were not queried themselves
  random    : seeded random columns
Oracle: --oracle sim (simulated reranker, error p), --oracle local (open-weight LLM via llama.cpp),
or --oracle claude (needs API key).
Candidate pool = labelled source columns for every policy (documented; GT exists only for these)."""
import sys, os, argparse, pickle, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from msm.data import load_gdc
from msm.network import ScoreGraph, network_decide
from msm.profile import profile_table

ap = argparse.ArgumentParser()
ap.add_argument("--oracle", default="sim"); ap.add_argument("--perr", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3])
ap.add_argument("--fracs", nargs="+", type=float, default=[0.0, 0.1, 0.25, 0.5, 1.0])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4]); ap.add_argument("--K", type=int, default=10)
ap.add_argument("--tau", type=float, default=0.70); ap.add_argument("--method", default="ours_evid")
a = ap.parse_args()

S, T, gt = load_gdc(); gt = {k: {x.strip() for x in v} for k, v in gt.items()}
names = [s.name for s in S]; tcols = list(T.df.columns)
sc = pickle.load(open(f"results/gdc/scores_{a.method}.pkl", "rb"))
G = ScoreGraph([s.df.shape[1] for s in S])
for (x, y), M in sc["ss"].items():
    G.set(names.index(x), names.index(y), M)
_, clusters = network_decide(G, a.tau, return_clusters=True)
cl_of = {}
for C in clusters:
    for (t, c) in C:
        cl_of[(names[t], list(S[t].df.columns)[c])] = [(names[u], list(S[u].df.columns)[v]) for (u, v) in C]

items = [k for k in gt if k[1] in list(S[names.index(k[0])].df.columns)]
topk, margin = {}, {}
for (st, col) in items:
    row = sc["st"][st][list(S[names.index(st)].df.columns).index(col)]
    o = np.argsort(-row, kind="stable")[: a.K]
    topk[(st, col)] = [tcols[j] for j in o]
    margin[(st, col)] = float(row[o[0]] - row[o[1]])
labelled = set(items)

def disagreement(it):
    mates = [m for m in cl_of.get(it, [it]) if m in topk and m != it]
    if not mates:
        return 0.0
    return float(np.mean([topk[m][0] != topk[it][0] for m in mates]))

def run(policy, frac, ask, seed):
    rng = np.random.default_rng(seed)
    B = int(round(frac * len(items)))
    if policy == "random":
        order = [items[i] for i in rng.permutation(len(items))]
    elif policy == "margin":
        order = sorted(items, key=lambda it: margin[it])
    else:  # network / all
        order = sorted(items, key=lambda it: -((1 - min(1, margin[it] / 0.2)) + disagreement(it)) * len(cl_of.get(it, [it])))
    if policy == "all":
        B = len(items)
    pred = {it: topk[it][0] for it in items}
    queried = set()
    for it in order[:B]:
        r = ask(it)
        queried.add(it)
        if r["choice"] >= 0:
            pred[it] = topk[it][r["choice"]]
            if policy == "network":
                for m in cl_of.get(it, []):
                    if m in labelled and m not in queried and pred[it] in topk[m]:
                        pred[m] = pred[it]
    hits = [pred[it] in gt[it] for it in items]
    PER_ITEM[(policy, frac, seed)] = hits
    return float(np.mean(hits)), B

rows = []
PER_ITEM = {}
if a.oracle == "sim":
    from msm.llm import SimulatedReranker
    for p in a.perr:
        for seed in a.seeds:
            for policy in ["all", "margin", "network", "random"]:
                for frac in (a.fracs if policy != "all" else [1.0]):
                    orc = SimulatedReranker(p, seed * 1000 + int(100 * p))
                    acc, B = run(policy, frac, lambda it: orc.rerank_gold(topk[it], gt[it]), seed)
                    rows.append(dict(oracle="sim", p_err=p, seed=seed, policy=policy, frac=frac, calls=B, hit1=acc))
    out = "results/gdc/gdc_agent_sim.csv"
else:
    if a.oracle == "local":
        from msm.claude_llm import make_llm
        from msm.local_llm import MODEL as _M
        R = make_llm(_M)   # MSM_LOCAL_MODEL: open-weight model via llama.cpp, or claude-* via the Claude API
    else:
        from msm.llm import ClaudeReranker
        R = ClaudeReranker()
    PS = {s.name: {p.column: p for p in profile_table(s.name, s.df)} for s in S}
    PT = {p.column: p for p in profile_table("GDC", T.df)}
    for policy in ["all", "margin", "network", "random"]:
        for frac in (a.fracs if policy != "all" else [1.0]):
            for seed in (a.seeds if policy == "random" else [0]):
                acc, B = run(policy, frac, lambda it: R.rerank(PS[it[0]][it[1]], [PT[c] for c in topk[it]]), seed)
                rows.append(dict(oracle=R.model, seed=seed, policy=policy, frac=frac, calls=B, hit1=acc,
                                 api_calls_total=R.calls, in_tok_total=R.in_tok, out_tok_total=R.out_tok))
    out = f"results/gdc/gdc_agent_{R.model}.csv"
pd.DataFrame(rows).to_csv(out, index=False)
if a.oracle != "sim":
    pd.DataFrame({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in PER_ITEM.items()},
                 index=[f"{s}|{c}" for s, c in items]).to_csv(out.replace(".csv", "_per_item.csv"))
df = pd.DataFrame(rows)
print(df.groupby([c for c in ["p_err", "policy", "frac"] if c in df])["hit1"].mean().unstack().round(3).to_string())
print("K-candidate recall ceiling:", np.mean([any(c in gt[it] for c in topk[it]) for it in items]).round(3), "n_items", len(items))

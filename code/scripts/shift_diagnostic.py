"""Label-free check of whether the verifier behaves on a test domain as it did on DEV: share of MATCH verdicts
among the pairs the network policy queried (first verdict per pair, soft/network, largest budget), on DEV
(devpolicy run) and on each test domain. Needs no test labels; test error rates are reported for reference only."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct-q4_k_m_v2"
pol = json.load(open(f"results/agent_llm/devpolicy_{model}.json"))["network"]
dev_yes = (pol["pos"] - pol["fn"] + pol["fp"]) / pol["n"]
rows = [dict(domain="TPC-DI (dev)", n=pol["n"], match_verdict_rate=dev_yes, gold_match_rate=pol["pos"] / pol["n"],
             fpr=pol["fp"] / pol["neg"], fnr=pol["fn"] / pol["pos"])]
T = pd.read_json(f"results/agent_llm/test_{model}_trace.jsonl", lines=True)
T = T[(T.config == "soft/network") & (T.budget == T.budget.max()) & T.verdict.notna() & ~T.reask.astype(bool)]
T["key"] = T.apply(lambda r: (r.domain, r.k, r.seed, str(sorted([r.a, r.b]))), axis=1)
T = T.drop_duplicates("key")
for d, g in T.groupby("domain"):
    y = g.gold.astype(bool); v = g.verdict.astype(bool)
    rows.append(dict(domain=d, n=len(g), match_verdict_rate=float(v.mean()), gold_match_rate=float(y.mean()),
                     fpr=float((v & ~y).sum() / max((~y).sum(), 1)), fnr=float((~v & y).sum() / max(y.sum(), 1))))
out = pd.DataFrame(rows); print(out.to_string())
out.to_csv(f"results/agent_llm/shift_diagnostic_{model}.csv", index=False)

"""SIMULATED-ORACLE experiment on Valentine-MS (no LLM). Oracle = ground truth with error rate p.
Compares selection policies at equal budgets. Outputs results/agent_sim/*.csv.
Clearly a simulation: used to test the selection/propagation mechanism (H2, H3) independent of any LLM."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from msm.network import prf, transitivity_violations
from msm.llm import SimulatedOracle
from msm import agent
from scripts.run_network import networks, load, build

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="ours_evid"); ap.add_argument("--pool", default="all")
ap.add_argument("--ks", nargs="+", type=int, default=[5, 10]); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--budgets", nargs="+", type=int, default=[0, 10, 25, 50, 100, 200])
ap.add_argument("--perr", nargs="+", type=float, default=[0.0, 0.1, 0.2])
ap.add_argument("--domains", nargs="+", default=["OpenData", "ChEMBL", "TPC-DI"])
a = ap.parse_args()
tau = json.load(open(f"results/network/tau_{a.method}_{a.pool}.json"))["network"][0]
os.makedirs("results/agent_sim", exist_ok=True)
rows = []
CONFIGS = [("network", True, True), ("network", True, False), ("network", False, False),
           ("margin", True, True), ("random", True, True), ("topscore", True, True)]
for d in a.domains:
    sc = load(d, a.method)
    for k, s, net in networks(d, a.pool, a.ks, a.seeds):
        G, gold = build(net, sc)
        n_cand = len(agent.candidates(G))
        for p in a.perr:
            for B in a.budgets:
                for pol, prop, corr in CONFIGS:
                    orc = SimulatedOracle(gold, p, seed=10_000 * s + int(p * 100) + B)
                    links, trace = agent.run(G, tau, lambda x, y, c: orc.verify_pair(x, y), B, pol, batch=10,
                                             propagate=prop, self_correct=corr, seed=s)
                    r = prf(links, gold)
                    r.update(domain=d, k=k, seed=s, p_err=p, budget=B, policy=pol, propagate=prop, self_correct=corr,
                             calls=orc.calls, n_candidates=n_cand, violations=transitivity_violations(links),
                             reasks=sum(t["reask"] for t in trace))
                    rows.append(r)
        print(d, k, s, flush=True)
pd.DataFrame(rows).to_csv(f"results/agent_sim/sim_{a.method}_{a.pool}_{"-".join(a.domains)}.csv", index=False)

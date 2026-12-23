"""SIMULATED-ORACLE experiment v2: hard constraints (expert assumption) vs soft Bayesian updates
(noisy-oracle assumption). Calibrator and soft-mode tau fitted on DEV (TPC-DI) at budget 0 only.
Oracle error rate p in {0, .1, .2}; the method assumes eps=0.1 regardless (true p unknown to it)."""
import sys, os, json, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from msm.network import prf, transitivity_violations, network_decide, ScoreGraph
from msm.llm import SimulatedOracle
from msm.calibrate import Calibrator
from msm import agent
from scripts.run_network import networks, load, build

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="ours_evid"); ap.add_argument("--pool", default="all")
ap.add_argument("--ks", nargs="+", type=int, default=[5, 10]); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--budgets", nargs="+", type=int, default=[0, 20, 50, 100, 200])
ap.add_argument("--perr", nargs="+", type=float, default=[0.0, 0.1, 0.2])
ap.add_argument("--domains", nargs="+", default=["OpenData", "ChEMBL", "TPC-DI"])
ap.add_argument("--eps", type=float, default=0.1)
ap.add_argument("--only", nargs="*", default=None, help="run only these config names")
ap.add_argument("--tag", default="")
a = ap.parse_args()
os.makedirs("results/agent_sim2", exist_ok=True)

# ---- calibration + soft tau on DEV only ----
calp = f"results/agent_sim2/calib_{a.method}_{a.pool}.pkl"
if os.path.exists(calp):
    cal, tau_p = pickle.load(open(calp, "rb"))
else:
    sc = load("TPC-DI", a.method); S, Y = [], []
    devnets = networks("TPC-DI", a.pool, a.ks, a.seeds)
    for k, s, net in devnets:
        G, gold = build(net, sc)
        for l in agent.candidates(G):
            x, y = tuple(l); S.append(G.score(x, y)); Y.append(l in gold)
    cal = Calibrator().fit(S, Y)
    best = (-1, None)
    for tau in np.round(np.arange(0.05, 0.96, 0.05), 2):
        f = []
        for k, s, net in devnets:
            G, gold = build(net, sc)
            for key in G.S: G.S[key] = cal(G.S[key])
            f.append(prf(network_decide(G, tau), gold)["f1"])
        if np.mean(f) > best[0]: best = (np.mean(f), float(tau))
    tau_p = best[1]
    pickle.dump((cal, tau_p), open(calp, "wb"))
    json.dump({"calibrator": cal.params(), "tau_p": tau_p, "dev_f1": best[0]}, open(calp.replace(".pkl", ".json"), "w"))
tau_h = json.load(open(f"results/network/tau_{a.method}_{a.pool}.json"))["network"][0]
print("tau_p", tau_p, "tau_hard", tau_h, flush=True)

CONFIGS = [  # name, mode, policy, propagate, self_correct, sticky
    ("hard/network", "hard", "network", True, True, False),
    ("soft/network", "soft", "network", True, True, False),
    ("soft/network/sticky", "soft", "network", True, True, True),
    ("soft/network/no-selfcorrect", "soft", "network", True, False, False),
    ("soft/network/no-propagation", "soft", "network", False, False, False),
    ("soft/margin", "soft", "margin", True, True, False),
    ("soft/random", "soft", "random", True, True, False),
    ("soft/topscore", "soft", "topscore", True, True, False),
]
if a.only:
    CONFIGS = [c for c in CONFIGS if c[0] in a.only]
rows = []
for d in a.domains:
    sc = load(d, a.method)
    for k, s, net in networks(d, a.pool, a.ks, a.seeds):
        G, gold = build(net, sc)
        for p in a.perr:
            for B in a.budgets:
                for name, mode, pol, prop, corr, sticky in CONFIGS:
                    orc = SimulatedOracle(gold, p, seed=10_000 * s + int(p * 100) + B, sticky=sticky)
                    links, trace = agent.run(G, tau_h,
                                             lambda x, y, c: orc.verify_pair(x, y), B, pol, batch=10,
                                             propagate=prop, self_correct=corr, seed=s, mode=mode, eps=a.eps,
                                             cal_coef=cal.params()["coef"])
                    r = prf(links, gold)
                    r.update(domain=d, k=k, seed=s, p_err=p, budget=B, config=name, calls=orc.calls,
                             violations=transitivity_violations(links), reasks=sum(t["reask"] for t in trace))
                    rows.append(r)
        print(d, k, s, flush=True)
        pd.DataFrame(rows).to_csv(f"results/agent_sim2/sim2_{a.method}_{a.pool}_{'-'.join(a.domains)}{a.tag}.csv", index=False)

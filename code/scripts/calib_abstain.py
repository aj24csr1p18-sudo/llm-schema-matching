"""Calibration and abstention of candidate correspondences (no LLM).
Calibrator (Platt on logit score) and abstention thresholds are fitted on the DEV domain (TPC-DI) only,
then applied unchanged to the test domains. Candidates = agent.candidates(G) (top-3 per column, score>=0.05)."""
import sys, os, json, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from msm import agent
from scripts.run_network import networks, load, build

METHOD, POOL, KS, SEEDS = "ours_evid", "all", [5, 10], [0, 1, 2, 3, 4]
cal, _ = pickle.load(open(f"results/agent_sim2/calib_{METHOD}_{POOL}.pkl", "rb"))

def collect(d):
    sc = load(d, METHOD); S, Y, N = [], [], []
    for k, s, net in networks(d, POOL, KS, SEEDS):
        G, gold = build(net, sc)
        for l in agent.candidates(G):
            x, y = tuple(l); S.append(G.score(x, y)); Y.append(int(l in gold)); N.append(f"{k}/{s}")
    S = np.array(S); return S, cal(S), np.array(Y), np.array(N)

def ece(p, y, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)

def selective(p, y, lo, hi):
    acc = p >= hi; rej = p <= lo; auto = acc | rej
    correct = (acc & (y == 1)) | (rej & (y == 0))
    return dict(coverage=float(auto.mean()), auto_acc=float(correct[auto].mean()) if auto.any() else float("nan"),
                accept_prec=float(y[acc].mean()) if acc.any() else float("nan"),
                reject_npv=float(1 - y[rej].mean()) if rej.any() else float("nan"),
                deferred=int((~auto).sum()), n=int(len(p)))

def aurc(p, y):
    conf = np.maximum(p, 1 - p); pred = (p >= 0.5).astype(int); err = (pred != y).astype(float)
    o = np.argsort(-conf); cum = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
    return float(cum.mean())

# thresholds on DEV: widest automatic coverage with dev auto-decision accuracy >= target
Sd, Pd, Yd, _ = collect("TPC-DI")
grid = np.round(np.arange(0.02, 0.99, 0.02), 2)
thr = {}
for target in [0.90, 0.95]:
    best = None
    for lo in grid:
        for hi in grid:
            if hi <= lo: continue
            r = selective(Pd, Yd, lo, hi)
            if r["auto_acc"] >= target and (best is None or r["coverage"] > best[0]): best = (r["coverage"], float(lo), float(hi))
    thr[str(target)] = {"lo": best[1], "hi": best[2], "dev_coverage": best[0]}
print("thresholds", thr, flush=True)

rows, bal = [], []
for d in ["TPC-DI", "ChEMBL", "OpenData"]:
    S, P, Y, N = collect(d)
    r = dict(domain=d, split="dev" if d == "TPC-DI" else "test", n=len(P), pos_rate=float(Y.mean()),
             brier_raw=float(np.mean((S - Y) ** 2)), ece_raw=ece(S, Y),
             brier_cal=float(np.mean((P - Y) ** 2)), ece_cal=ece(P, Y), aurc_cal=aurc(P, Y))
    for t, th in thr.items():
        sr = selective(P, Y, th["lo"], th["hi"])
        for kk, v in sr.items(): r[f"{kk}@{t}"] = v
    rows.append(r)
    # reliability bins for the figure/table
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        m = (P >= edges[i]) & (P < edges[i + 1] if i < 9 else P <= 1)
        bal.append(dict(domain=d, bin=i, n=int(m.sum()), mean_p=float(P[m].mean()) if m.any() else None,
                        frac_pos=float(Y[m].mean()) if m.any() else None))
pd.DataFrame(rows).to_csv("results/calibration/calib_abstain.csv", index=False)
pd.DataFrame(bal).to_csv("results/calibration/reliability_bins.csv", index=False)
json.dump(thr, open("results/calibration/abstain_thresholds_dev.json", "w"), indent=1)
print(pd.DataFrame(rows).T.to_string())

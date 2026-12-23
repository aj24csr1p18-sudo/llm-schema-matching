"""Valentine-MS network experiment: pairwise vs network-level decisions over the same cached scores.
Protocol: tau tuned per (method, decision) on the DEV domain (TPC-DI) only, then frozen for test domains.
Usage: python scripts/run_network.py --methods ... --ks 3 5 10 --seeds 0 1 2 3 4 --pool all|noisy"""
import sys, os, argparse, pickle, random, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from msm.data import valentine_ms_pool
from msm.network import ScoreGraph, pairwise_decide, network_decide, gold_links, prf, transitivity_violations

DEV, TEST = "TPC-DI", ["OpenData", "ChEMBL"]
GRID = np.round(np.arange(0.02, 1.0001, 0.02), 2)
NOISY = ("_ac2_", "_ac3_", "_ac4_", "_ac5_")


def load(domain, method):
    return pickle.load(open(f"results/scores/{domain}/{method}.pkl", "rb"))


def networks(domain, pool_kind, ks, seeds):
    pool = valentine_ms_pool(domain)
    if pool_kind == "noisy":
        pool = [t for t in pool if any(x in t.name for x in NOISY)]
    out = []
    for k in ks:
        for s in seeds:
            rng = random.Random(1000 * k + s)
            out.append((k, s, rng.sample(pool, k)))
    return out


def build(net, sc):
    G = ScoreGraph([t.df.shape[1] for t in net])
    for i in range(len(net)):
        for j in range(i + 1, len(net)):
            a, b = net[i].name, net[j].name
            M = sc["scores"][(a, b)] if (a, b) in sc["scores"] else sc["scores"][(b, a)].T
            G.set(i, j, M)
    gold = gold_links([t.identity for t in net], [list(t.df.columns) for t in net])
    return G, gold


def evaluate(domain, method, pool_kind, ks, seeds, taus):
    sc = load(domain, method)
    rows = []
    for k, s, net in networks(domain, pool_kind, ks, seeds):
        G, gold = build(net, sc)
        for dec, fn in (("pairwise", pairwise_decide), ("network", network_decide)):
            for tau in taus[dec]:
                t0 = time.time()
                pred = fn(G, tau)
                r = prf(pred, gold)
                r.update(domain=domain, method=method, decision=dec, pool=pool_kind, k=k, seed=s, tau=float(tau),
                         violations=transitivity_violations(pred), decide_sec=time.time() - t0,
                         tables="|".join(t.name for t in net))
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ks", nargs="+", type=int, default=[3, 5, 10])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--pool", default="all")
    ap.add_argument("--out", default="results/network")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for m in a.methods:
        dev = pd.DataFrame(evaluate(DEV, m, a.pool, a.ks, a.seeds, {"pairwise": GRID, "network": GRID}))
        dev.to_csv(f"{a.out}/dev_grid_{m}_{a.pool}.csv", index=False)
        best = dev.groupby(["decision", "tau"]).f1.mean().reset_index().sort_values("f1", ascending=False).groupby("decision").head(1)
        taus = {r.decision: [r.tau] for r in best.itertuples()}
        json.dump(taus, open(f"{a.out}/tau_{m}_{a.pool}.json", "w"))
        rows = []
        for d in [DEV] + TEST:
            rows += evaluate(d, m, a.pool, a.ks, a.seeds, taus)
        df = pd.DataFrame(rows); df.to_csv(f"{a.out}/test_{m}_{a.pool}.csv", index=False)
        summ = df.groupby(["domain", "decision"])[["precision", "recall", "f1", "violations"]].mean().round(3)
        print(m, a.pool, taus); print(summ.to_string(), flush=True)


if __name__ == "__main__":
    main()

"""GDC benchmark (10 tumour studies -> GDC standard, 736 attributes). Multi-source setting:
the 10 studies are the sources and the GDC schema is a shared target.
Metrics per labelled source column: MRR and Hit@1/@3/@5 over the 736 target attributes
(a hit = any gold target). Network method = cluster source columns across studies with the
constrained consistency clustering, then rank targets by (1-beta)*s(a,t) + beta*mean_{b in C(a)} s(b,t).
(tau, beta) tuned by leave-one-study-out over the other 9 studies' labels; reported on the held-out study."""
import sys, os, json, pickle, itertools, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from msm.data import load_gdc
from msm.profile import profile_table, Embedder
from msm import scorers
from msm.network import ScoreGraph, network_decide

OUT = "results/gdc"; os.makedirs(OUT, exist_ok=True)
TAUS = np.round(np.arange(0.3, 0.96, 0.05), 2)
BETAS = [0.0, 0.25, 0.5, 0.75]


def score_all(method):
    path = f"{OUT}/scores_{method}.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    S, T, gt = load_gdc()
    t0 = time.time()
    if method.startswith("valentine_"):
        st = {s.name: scorers.valentine_matrix(s.df, T.df, method[10:]) for s in S}
        ss = None
    else:
        emb = Embedder()
        PT = profile_table("GDC", T.df)
        PS = {s.name: profile_table(s.name, s.df) for s in S}
        def sc(A, B):
            ev = scorers.evidence(A, B, emb)
            return scorers.combine(ev) if method == "ours_evid" else ev[method]
        st = {s.name: sc(PS[s.name], PT) for s in S}
        ss = {(a.name, b.name): sc(PS[a.name], PS[b.name]) for a, b in itertools.combinations(S, 2)}
        emb.save()
    res = {"st": st, "ss": ss, "sec": time.time() - t0}
    pickle.dump(res, open(path, "wb"))
    return res


def rank_metrics(scores_row, tcols, gold):
    order = np.argsort(-scores_row, kind="stable")
    ranks = [i + 1 for i, j in enumerate(order) if tcols[j] in gold]
    r = ranks[0] if ranks else len(tcols) + 1
    return {"rr": 1.0 / r, "hit1": r <= 1, "hit3": r <= 3, "hit5": r <= 5, "rank": r}


def consensus(S, sc, tau, beta, ss_override=None):
    """Returns {study: adjusted score matrix vs target}."""
    if beta == 0 or sc["ss"] is None:
        return sc["st"]
    names = [s.name for s in S]
    G = ScoreGraph([s.df.shape[1] for s in S])
    for (a, b), M in sc["ss"].items():
        G.set(names.index(a), names.index(b), M)
    _, clusters = network_decide(G, tau, return_clusters=True)
    out = {n: sc["st"][n].copy() for n in names}
    for C in clusters:
        if len(C) < 2:
            continue
        rows = np.stack([sc["st"][names[t]][c] for t, c in C])
        tot = rows.sum(0)
        for i, (t, c) in enumerate(C):
            others = (tot - rows[i]) / (len(C) - 1)
            out[names[t]][c] = (1 - beta) * rows[i] + beta * others
    return out


def evaluate(S, T, gt, adj, studies):
    tcols = list(T.df.columns)
    rows = []
    for s in S:
        if s.name not in studies:
            continue
        cols = list(s.df.columns)
        for (st, col), gold in gt.items():
            if st != s.name or col not in cols:
                continue
            m = rank_metrics(adj[s.name][cols.index(col)], tcols, gold)
            m.update(study=st, column=col); rows.append(m)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--methods", nargs="+", required=True); a = ap.parse_args()
    S, T, gt = load_gdc()
    gt = {k: {x.strip() for x in v} for k, v in gt.items()}
    names = [s.name for s in S]
    allrows = []
    for m in a.methods:
        sc = score_all(m)
        # pairwise (no network) baseline
        for r in evaluate(S, T, gt, sc["st"], set(names)):
            r.update(method=m, decision="pairwise", tau=None, beta=0.0); allrows.append(r)
        if sc["ss"] is None:
            continue
        cache = {}
        for tau in TAUS:
            for beta in BETAS[1:]:
                adj = consensus(S, sc, tau, beta)
                cache[(tau, beta)] = pd.DataFrame(evaluate(S, T, gt, adj, set(names)))
        for held in names:  # leave-one-study-out tuning
            best = max(cache, key=lambda k: cache[k][cache[k].study != held].rr.mean())
            df = cache[best]
            for r in df[df.study == held].to_dict("records"):
                r.update(method=m, decision="network", tau=float(best[0]), beta=best[1]); allrows.append(r)
    df = pd.DataFrame(allrows)
    df.to_csv(f"{OUT}/gdc_results_{'_'.join(a.methods)}.csv", index=False)
    print(df.groupby(["method", "decision"])[["rr", "hit1", "hit3", "hit5"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

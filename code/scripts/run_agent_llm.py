"""REAL-LLM experiment on Valentine-MS: the budgeted verifier agent with an open-weight LLM (llama.cpp).
Step 1 (--stage dev): estimate the verifier's error rate eps on the DEV domain (TPC-DI) from a seeded
          sample of candidate pairs; nothing from test domains is used.
Step 2 (--stage test): run the agent configs on test domains with eps fixed from dev; tau, calibrator and
          scores are exactly those of the simulated runs. LLM-only baseline: verify every candidate pair
          (top-3 per column) and keep pairs the LLM accepts, resolved 1:1 by score (no network inference).
All LLM calls are cached, so a pair asked by several configs is paid for once (reported per config as
`calls`, i.e. budget used, and globally as unique calls)."""
import sys, os, json, argparse, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from msm.network import prf, transitivity_violations, network_decide, pairwise_decide
from msm.profile import profile_table
from msm.scorers import overlap_scores
from msm.llm import evidence_card
from msm.local_llm import LocalLLM
from msm import agent
from scripts.run_network import networks, load, build
if os.environ.get("MSM_LIGHT"):   # precomputed profiles instead of raw tables (scripts/export_light.py)
    _LIGHT = pickle.load(open(os.environ["MSM_LIGHT"], "rb"))
    def networks(domain, pool_kind, ks, seeds):
        return [(k, s, _LIGHT[(domain, k, s)]) for k in ks for s in seeds]

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["dev", "devpolicy", "test", "count", "hardset", "evalset"], required=True)
ap.add_argument("--dev_budget", type=int, default=50)
ap.add_argument("--policies", nargs="+", default=["network", "margin", "random"])
ap.add_argument("--dev_seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--method", default="ours_evid"); ap.add_argument("--pool", default="all")
ap.add_argument("--ks", nargs="+", type=int, default=[5]); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--budgets", nargs="+", type=int, default=[0, 25, 50, 100])
ap.add_argument("--domains", nargs="+", default=["ChEMBL", "OpenData"])
ap.add_argument("--ndev", type=int, default=200)
ap.add_argument("--configs", nargs="+", default=["hard/network", "soft/network", "soft/margin", "soft/random", "soft/topscore"])
ap.add_argument("--llm_only", action="store_true")
ap.add_argument("--tag", default="")
ap.add_argument("--set", default="results/agent_llm/dev_hardset.json")
a = ap.parse_args()
OUT = "results/agent_llm"; os.makedirs(OUT, exist_ok=True)
MODEL = os.environ.get("MSM_LOCAL_MODEL", "qwen2.5-3b-instruct-q4_k_m")
from msm.local_llm import PROMPT
MID = MODEL if PROMPT == "v1" else f"{MODEL}_{PROMPT}"   # result-file id: model + prompt version


def eps_start():
    """Error rates used while COLLECTING on-policy dev statistics: the balanced random dev sample if it exists,
    otherwise the fixed dev hard set (evalset). Both are DEV data."""
    f = f"{OUT}/dev_{MID}.json"
    if os.path.exists(f):
        d = json.load(open(f)); return (d["fpr_smoothed"], d["fnr_smoothed"]), f
    d = json.load(open(f"{OUT}/evalset_{MODEL}_{PROMPT}.json"))
    return ((d["fp"] + 1) / (d["neg"] + 2), (d["fn"] + 1) / (d["pos"] + 2)), f"{OUT}/evalset_{MODEL}_{PROMPT}.json"
from msm.claude_llm import make_llm
llm = None if a.stage == "count" else make_llm(MODEL)
cal = pickle.load(open(f"results/agent_sim2/calib_{a.method}_{a.pool}.pkl", "rb"))[0]
tau = json.load(open(f"results/network/tau_{a.method}_{a.pool}.json"))["network"][0]


class Asker:
    """Builds evidence cards for nodes (table_idx, col_idx) of one network. Sources anonymised as S1..Sk."""
    def __init__(self, net):
        self.P = [getattr(t, "prof", None) or profile_table(f"S{i+1}", t.df) for i, t in enumerate(net)]
        self.ov = {}

    def overlap(self, a, b):
        pa, pb = self.P[a[0]][a[1]], self.P[b[0]][b[1]]
        if pa.values and pb.values:
            return len(pa.values & pb.values) / min(len(pa.values), len(pb.values))
        return 0.0

    def card(self, a, b, ctx):
        c = ("an earlier verdict on this pair conflicts with the other matches in the network; re-check carefully"
             if ctx == "conflict" else None)
        return evidence_card(self.P[a[0]][a[1]], self.P[b[0]][b[1]], self.overlap(a, b), c)

    def __call__(self, a, b, ctx):
        r = llm.verify(self.card(a, b, ctx))
        return {"match": r.get("match"), "confidence": r.get("confidence")}


if a.stage == "count":
    for d in a.domains + ["TPC-DI"]:
        sc = load(d, a.method)
        for k, s, net in networks(d, a.pool, a.ks, a.seeds):
            G, gold = build(net, sc)
            print(d, k, s, "candidates", len(agent.candidates(G)), "gold", len(gold))
    sys.exit()

if a.stage == "dev":
    sc = load("TPC-DI", a.method)
    items = []
    for k, s, net in networks("TPC-DI", a.pool, a.ks, a.seeds):
        G, gold = build(net, sc)
        for l in agent.candidates(G):
            items.append((k, s, l, l in gold))
    rng = np.random.default_rng(0)
    pos = [i for i, x in enumerate(items) if x[3]]; neg = [i for i, x in enumerate(items) if not x[3]]
    half = a.ndev // 2   # balanced sample so both error types are estimated
    pick = list(rng.choice(pos, min(half, len(pos)), replace=False)) + list(rng.choice(neg, min(half, len(neg)), replace=False))
    nets = {(k, s): net for k, s, net in networks("TPC-DI", a.pool, a.ks, a.seeds)}
    askers = {}
    rows = []
    t0 = time.time()
    for n, i in enumerate(pick):
        k, s, l, y = items[i]
        if (k, s) not in askers: askers[(k, s)] = Asker(nets[(k, s)])
        x, z = tuple(sorted(l))
        r = askers[(k, s)](x, z, None)
        G, _ = build(nets[(k, s)], sc)
        rows.append({"k": k, "seed": s, "a": x, "b": z, "gold": y, "llm": r["match"], "conf": r["confidence"],
                     "score": G.score(x, z)})
        if n % 10 == 0:
            print(n, f"{time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/dev_{MID}{a.tag}.csv", index=False)
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/dev_{MID}{a.tag}.csv", index=False)
    ok = df.llm.notna()
    neg, pos = (~df.gold & ok).sum(), (df.gold & ok).sum()
    fp, fn = ((df.llm == True) & ~df.gold & ok).sum(), ((df.llm == False) & df.gold & ok).sum()
    fpr, fnr = float(fp / neg), float(fn / pos)
    # Laplace-smoothed (add-one) rates used by the method, so a zero count never gives an infinite update
    fpr_s, fnr_s = float((fp + 1) / (neg + 2)), float((fn + 1) / (pos + 2))
    summ = {"model": MODEL, "n": int(len(df)), "parse_fail": int((~ok).sum()), "fpr": fpr, "fnr": fnr,
            "fpr_smoothed": fpr_s, "fnr_smoothed": fnr_s, "eps": (fpr + fnr) / 2, "unique_calls": llm.calls, "llm_seconds": llm.latency,
            "in_tokens": llm.in_tok, "out_tokens": llm.out_tok}
    json.dump(summ, open(f"{OUT}/dev_{MID}{a.tag}.json", "w"), indent=1); print(summ)
    sys.exit()

if a.stage == "devpolicy":
    # ON-POLICY error rates: the verifier's error rate on the pairs a policy actually selects differs
    # from its rate on a random sample (selected pairs are the hard ones). Estimated on DEV only.
    eps0, eps0_src = eps_start()
    sc = load("TPC-DI", a.method); res = {}
    for pol in a.policies:
        fp = fn = neg = pos = 0
        for k, s, net in networks("TPC-DI", a.pool, a.ks, a.dev_seeds):
            G, gold = build(net, sc); ask = Asker(net)
            _, trace = agent.run(G, tau, ask, a.dev_budget, pol, batch=10, propagate=True, self_correct=True,
                                 seed=s, mode="soft", eps=eps0, cal_coef=cal.params()["coef"])
            for t in trace:
                if t["verdict"] is None: continue
                y = frozenset({t["a"], t["b"]}) in gold
                pos += y; neg += (not y)
                fp += (not y) and t["verdict"]; fn += y and (not t["verdict"])
            print(pol, k, s, "calls", llm.calls, flush=True)
        res[pol] = {"n": pos + neg, "pos": int(pos), "neg": int(neg), "fp": int(fp), "fn": int(fn),
                    "fpr_smoothed": (fp + 1) / (neg + 2), "fnr_smoothed": (fn + 1) / (pos + 2)}
        print(pol, res[pol], flush=True)
    res["_meta"] = {"dev_budget": a.dev_budget, "dev_seeds": a.dev_seeds, "ks": a.ks, "eps_used_while_collecting": eps0,
                    "eps_source": eps0_src, "model": MODEL, "prompt": PROMPT}
    json.dump(res, open(f"{OUT}/devpolicy_{MID}.json", "w"), indent=1)
    sys.exit()

if a.stage == "hardset":
    # Replays the network-policy DEV run of the current model/prompt (all calls must be cached) and stores
    # the queried pairs with their evidence cards and gold labels: a fixed set for verifier/prompt selection.
    _d = json.load(open(f"{OUT}/dev_{MODEL}.json")); eps0 = (_d["fpr_smoothed"], _d["fnr_smoothed"])
    sc = load("TPC-DI", a.method); items, seen = [], set()
    for k, s, net in networks("TPC-DI", a.pool, a.ks, a.dev_seeds):
        G, gold = build(net, sc); ask = Asker(net)
        _, trace = agent.run(G, tau, ask, a.dev_budget, "network", batch=10, propagate=True, self_correct=True,
                             seed=s, mode="soft", eps=eps0, cal_coef=cal.params()["coef"])
        for t in trace:
            key = (k, s, t["a"], t["b"], t["reask"])
            if key in seen: continue
            seen.add(key)
            items.append({"k": k, "seed": s, "a": list(t["a"]), "b": list(t["b"]), "reask": t["reask"],
                          "card": ask.card(t["a"], t["b"], "conflict" if t["reask"] else None),
                          "gold": frozenset({t["a"], t["b"]}) in gold})
    json.dump(items, open(a.set, "w"))
    print("hardset", len(items), "pos", sum(i["gold"] for i in items), "new LLM calls", llm.calls)
    sys.exit()

if a.stage == "evalset":
    items = json.load(open(a.set)); rows = []
    for n, it in enumerate(items):
        r = llm.verify(it["card"])
        rows.append({"gold": it["gold"], "llm": r.get("match")})
        if n % 10 == 0: print(n, llm.calls, flush=True)
    df = pd.DataFrame(rows); pos, neg = df.gold.sum(), (~df.gold).sum()
    fp = int(((df.llm == True) & ~df.gold).sum()); fn = int(((df.llm == False) & df.gold).sum())
    res = {"model": MODEL, "prompt": PROMPT, "set": a.set, "n": len(df), "pos": int(pos), "neg": int(neg),
           "fp": fp, "fn": fn, "fpr": fp / neg, "fnr": fn / pos, "acc": float((df.llm == df.gold).mean()),
           "new_calls": llm.calls, "llm_seconds": llm.latency, "in_tokens": llm.in_tok, "out_tokens": llm.out_tok,
           "no_answer": int(df.llm.isna().sum())}
    print(res); json.dump(res, open(f"{OUT}/evalset_{MODEL}_{PROMPT}.json", "w"), indent=1)
    sys.exit()

# ---- test ----
eps_offpolicy, _src = eps_start()   # random-sample estimate (DEV) if available, else dev hard set
print("off-policy eps source", _src)
_pp = f"{OUT}/devpolicy_{MID}.json"
EPS_POL = {k: (v["fpr_smoothed"], v["fnr_smoothed"]) for k, v in json.load(open(_pp)).items() if not k.startswith("_")} if os.path.exists(_pp) else {}
eps = eps_offpolicy
print("tau", tau, "eps(dev, random sample)", eps_offpolicy, "on-policy", EPS_POL, flush=True)
SPEC = {"hard/network": ("hard", "network", True, True), "soft/network": ("soft", "network", True, True),
        "soft/network/no-selfcorrect": ("soft", "network", True, False),
        "soft/network/no-propagation": ("soft", "network", False, False),
        "soft/margin": ("soft", "margin", True, True), "soft/random": ("soft", "random", True, True),
        "soft/topscore": ("soft", "topscore", True, True),
        "soft/network/offpolicy-eps": ("soft", "network", True, True)}
rows = []
fn = f"{OUT}/test_{MID}{a.tag}.csv"
for d in a.domains:
    sc = load(d, a.method)
    for k, s, net in networks(d, a.pool, a.ks, a.seeds):
        G, gold = build(net, sc)
        ask = Asker(net)
        for B in a.budgets:
            for name in a.configs:
                if B == 0 and name != a.configs[0]:
                    continue
                mode, pol, prop, corr = SPEC[name]
                e = eps_offpolicy if name.endswith("offpolicy-eps") else EPS_POL.get(pol, eps_offpolicy)
                c0, t0 = llm.calls, time.time()
                links, trace = agent.run(G, tau, ask, B, pol, batch=10, propagate=prop, self_correct=corr,
                                         seed=s, mode=mode, eps=e, cal_coef=cal.params()["coef"])
                r = prf(links, gold)
                r.update(domain=d, k=k, seed=s, budget=B, config=name if B else "no-LLM network",
                         calls=len(trace), new_unique_calls=llm.calls - c0, wall_s=time.time() - t0,
                         violations=transitivity_violations(links), reasks=sum(t["reask"] for t in trace),
                         llm_wrong=sum((t["verdict"] is not None) and (t["verdict"] != (frozenset({t["a"], t["b"]}) in gold)) for t in trace))
                rows.append(r)
                pd.DataFrame(rows).to_csv(fn, index=False)
                with open(fn.replace(".csv", "_trace.jsonl"), "a") as tf:
                    for t in trace:
                        tf.write(json.dumps({"domain": d, "k": k, "seed": s, "budget": B, "config": name,
                                             "a": list(t["a"]), "b": list(t["b"]), "score": t["score"],
                                             "verdict": t["verdict"], "reask": t["reask"],
                                             "gold": frozenset({t["a"], t["b"]}) in gold}) + "\n")
            print(d, k, s, B, f"unique calls so far {llm.calls}", flush=True)
        if a.llm_only:
            cand = agent.candidates(G)
            acc = {l for l in cand if ask(*sorted(l), None)["match"]}
            # 1:1 per table pair, by score, among LLM-accepted pairs
            S2 = {key: M.copy() for key, M in G.S.items()}
            for (ti, tj), M in G.S.items():
                for x in range(M.shape[0]):
                    for y in range(M.shape[1]):
                        if frozenset({(ti, x), (tj, y)}) not in acc: M[x, y] = 0.0
                        else: M[x, y] = 1.0 + M[x, y]
            links = pairwise_decide(G, 1.0)
            G.S = S2
            r = prf(links, gold)
            r.update(domain=d, k=k, seed=s, budget=len(cand), config="LLM-only (all candidates, pairwise)", calls=len(cand),
                     violations=transitivity_violations(links))
            rows.append(r); pd.DataFrame(rows).to_csv(fn, index=False)
            print(d, k, s, "llm-only done", llm.calls, flush=True)
print("unique calls", llm.calls, "llm seconds", llm.latency, "in_tok", llm.in_tok, "out_tok", llm.out_tok)

"""Worked toy example for the slides: three tiny hand-made tables run through the REAL pipeline
(profiles -> evidence scores -> pairwise vs network decision -> budgeted soft verification with a real LLM ->
calibrated probabilities and decision records). Every number printed here comes from executing this script.
The tables are invented for illustration; they are not part of any benchmark.

Usage: MSM_LOCAL_MODEL=qwen2.5-14b-instruct-q4_k_m MSM_PROMPT=v2 python scripts/toy_example.py
Writes results/toy/toy_example.json."""
import sys, os, json, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from msm.profile import profile_table, Embedder
from msm.scorers import evidence, combine
from msm.network import ScoreGraph, pairwise_decide, network_decide, gold_links, prf, transitivity_violations
from msm.llm import evidence_card
from msm import agent
from msm.claude_llm import make_llm
from msm.local_llm import PROMPT

S1 = pd.DataFrame({  # CRM
    "cust_id": [101, 102, 103, 104, 105, 106],
    "full_name": ["Asha Rao", "Ravi Kumar", "Meena Iyer", "John Dsouza", "Priya Shah", "Arun Nair"],
    "city": ["Warangal", "Hyderabad", "Chennai", "Mumbai", "Pune", "Kochi"],
    "phone": ["9848011111", "9848022222", "9848033333", "9848044444", "9848055555", "9848066666"]})
S2 = pd.DataFrame({  # Billing
    "customer_no": [104, 105, 106, 107, 108, 109],
    "name": ["John Dsouza", "Priya Shah", "Arun Nair", "Kavya Reddy", "Imran Khan", "Sita Das"],
    "town": ["Mumbai", "Pune", "Kochi", "Warangal", "Delhi", "Kolkata"],
    "amount_due": [1200, 560, 0, 830, 2400, 150]})
S3 = pd.DataFrame({  # Support desk
    "client_ref": [102, 103, 107, 108, 110, 111],
    "contact_person": ["Ravi Kumar", "Meena Iyer", "Kavya Reddy", "Imran Khan", "Lata Joshi", "Vikram Sen"],
    "location": ["Hyderabad", "Chennai", "Warangal", "Delhi", "Jaipur", "Bhopal"],
    "mobile": ["9848022222", "9848033333", "9848077777", "9848088888", "9848099999", "9848000000"]})
TABLES = [("S1_CRM", S1), ("S2_Billing", S2), ("S3_Support", S3)]
IDENT = [{"cust_id": "customer id", "full_name": "name", "city": "city", "phone": "phone"},
         {"customer_no": "customer id", "name": "name", "town": "city", "amount_due": "amount due"},
         {"client_ref": "customer id", "contact_person": "name", "location": "city", "mobile": "phone"}]

out = {"note": "Hand-made toy tables, executed with the real code; not a benchmark result."}
cal = pickle.load(open("results/agent_sim2/calib_ours_evid_all.pkl", "rb"))[0]
tau = json.load(open("results/network/tau_ours_evid_all.json"))["network"][0]
c = cal.params()["coef"]
out["tau"] = tau; out["calibrator"] = cal.params()

# Stage 1: profiles
P = [profile_table(n, df) for n, df in TABLES]
out["profiles"] = {n: [{"column": p.column, "clean_name": p.name, "type": "numeric" if p.is_numeric else "text",
                        "top_values": p.top_values[:3]} for p in prof] for (n, _), prof in zip(TABLES, P)}
# Stage 2: evidence channels and combined score
emb = Embedder()
G = ScoreGraph([df.shape[1] for _, df in TABLES]); out["scores"] = {}
for i in range(3):
    for j in range(i + 1, 3):
        ev = evidence(P[i], P[j], emb); M = combine(ev); G.set(i, j, M)
        key = f"{TABLES[i][0]}~{TABLES[j][0]}"
        out["scores"][key] = {"rows": [p.column for p in P[i]], "cols": [p.column for p in P[j]],
                              "score": np.round(M, 3).tolist(),
                              "channels": {k: np.round(v, 3).tolist() for k, v in ev.items()}}
emb.save()
cols = [list(df.columns) for _, df in TABLES]
name = lambda n: f"{TABLES[n[0]][0].split('_')[0]}.{cols[n[0]][n[1]]}"
lk = lambda l: " -- ".join(sorted(name(n) for n in l))
gold = gold_links(IDENT, cols)
# Stage 3: pairwise vs network
pw = pairwise_decide(G, tau); net = network_decide(G, tau)
for tag, L in (("pairwise", pw), ("network", net)):
    out[tag] = {"links": sorted(lk(l) for l in L), "prf": prf(L, gold), "violations": transitivity_violations(L)}
out["gold"] = sorted(lk(l) for l in gold)
# Stage 4: budgeted soft verification with a real LLM
llm = make_llm(os.environ.get("MSM_LOCAL_MODEL", "qwen2.5-14b-instruct-q4_k_m"))
dev = json.load(open(f"results/agent_llm/devpolicy_{os.environ.get('MSM_LOCAL_MODEL', 'qwen2.5-14b-instruct-q4_k_m')}_{PROMPT}.json"))["network"]
eps = (dev["fpr_smoothed"], dev["fnr_smoothed"]); out["eps_dev"] = eps
asks = []
def ask(a, b, ctx):
    pa, pb = P[a[0]][a[1]], P[b[0]][b[1]]
    ov = len(pa.values & pb.values) / min(len(pa.values), len(pb.values)) if pa.values and pb.values else 0.0
    card = evidence_card(pa, pb, ov, None if ctx is None else "re-check")
    r = llm.verify(card)
    asks.append({"pair": f"{name(a)} -- {name(b)}", "score_before": round(G.score(a, b), 3), "card": card,
                 "verdict": r.get("match"), "confidence": r.get("confidence"), "cited": r.get("cited_evidence"),
                 "reason": r.get("reason")})
    return r
B = int(os.environ.get("TOY_BUDGET", "3"))
links, trace = agent.run(G, tau, ask, budget=B, policy="network", batch=1, mode="soft", eps=eps, cal_coef=c)[:2]
out["agent"] = {"budget": B, "model": llm.model, "prompt": PROMPT, "asks": asks,
                "trace": [{**t, "a": name(t["a"]), "b": name(t["b"]), "score": round(t["score"], 3)} for t in trace],
                "links": sorted(lk(l) for l in links), "prf": prf(links, gold), "violations": transitivity_violations(links)}
# Stage 5: calibrated probabilities of the final links (after the soft updates)
G2 = __import__("copy").deepcopy(G)
for t in trace:
    if t["verdict"] is not None:
        agent._set(G2, t["a"], t["b"], agent._soft(t["score"], bool(t["verdict"]), eps, c))
out["final_prob"] = {lk(l): round(float(cal(np.array([G2.score(*tuple(l))]))[0]), 3) for l in sorted(links, key=lk)}
os.makedirs("results/toy", exist_ok=True)
json.dump(out, open("results/toy/toy_example.json", "w"), indent=1, default=str)
print(json.dumps({k: out[k] for k in ["pairwise", "network", "agent", "final_prob"]}, indent=1, default=str)[:6000])

"""Magneto baseline on GDC (official code: github.com/VIDA-NYU/magneto-matcher, Apache-2.0, cloned at
commit recorded in logs). Zero-shot MPNet retriever + bipartite reranker (no LLM; LLM variant needs an API key).
Same metrics as run_gdc.py (MRR, Hit@k over 736 GDC attributes, labelled source columns only)."""
import sys, os, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAG = os.environ.get("MAGNETO_DIR", "/tmp/dl/magneto/algorithms/magneto")
sys.path.insert(0, MAG)
import numpy as np, pandas as pd
from magneto import Magneto
import magneto.magneto as _mm
import magneto.bp_reranker as _bp
# Compatibility shim: Magneto's bipartite reranker was written for an older valentine whose MatcherResults
# was a dict; valentine>=1.0's MatcherResults has no .pop/.update. Using plain dicts changes no score.
_bp.MatcherResults = dict
from msm.data import load_gdc

S, T, gt = load_gdc()
gt = {k: {x.strip() for x in v} for k, v in gt.items()}
tgt = pd.read_csv(os.path.join(os.environ.get("GDC_ROOT", "/tmp/data/gdc/GDC_new"), S[0].name, "target.csv"), low_memory=False)
rows = []
def score_rows(m, variant, st_name, dt):
    ranked = {}
    for ((_, sc), (_, tc)), score in m.items():
        ranked.setdefault(sc, []).append((score, tc))
    for (st, col), gold in gt.items():
        if st != st_name:
            continue
        lst = [tc for _, tc in sorted(ranked.get(col, []), key=lambda x: -x[0])]
        r = next((i + 1 for i, tc in enumerate(lst) if tc in gold), None)
        rows.append(dict(method=variant, decision="pairwise", study=st, column=col,
                         rr=1.0 / r if r else 0.0, hit1=bool(r and r <= 1), hit3=bool(r and r <= 3), hit5=bool(r and r <= 5),
                         rank=r, sec=dt))

# Zero-shot retrieval is computed once per study; the bipartite reranker (Magneto's own function, with
# the arguments get_matches passes to it) is then applied to that result, which is what
# Magneto(use_bp_reranker=True) does internally.
for s in S:
    src = pd.read_csv(os.path.join(os.environ.get("GDC_ROOT", "/tmp/data/gdc/GDC_new"), s.name, "source.csv"), low_memory=False)
    t0 = time.time()
    mag = Magneto(use_bp_reranker=False)
    m0 = dict(mag.get_matches(src, tgt))
    dt0 = time.time() - t0
    score_rows(m0, "magneto_zs", s.name, dt0)
    t1 = time.time()
    mbp = _bp.arrange_bipartite_matches(dict(m0), mag.df_source, "source", mag.df_target, "target")
    score_rows(mbp, "magneto_zs_bp", s.name, dt0 + time.time() - t1)
    print(s.name, f"{dt0:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv("results/gdc/gdc_results_magneto.partial.csv", index=False)
df = pd.DataFrame(rows)
os.makedirs("results/gdc", exist_ok=True)
df.to_csv("results/gdc/gdc_results_magneto.csv", index=False)
print(df.groupby("method")[["rr", "hit1", "hit3", "hit5"]].mean().round(3).to_string())

"""Exact McNemar tests (binomial on discordant columns) between GDC reranking policies, real LLM."""
import sys, pandas as pd, numpy as np
from scipy.stats import binomtest
f = sys.argv[1]
d = pd.read_csv(f, index_col=0).astype(bool)
def col(pol, fr, seed=0): return d[f"{pol}|{fr}|{seed}"]
pairs = [(("network", 0.1), ("network", 0.0)), (("all", 1.0), ("network", 0.0)), (("network", 0.1), ("all", 1.0)),
         (("network", 0.1), ("margin", 0.1)), (("network", 0.25), ("margin", 0.25)), (("margin", 0.5), ("network", 0.5)),
         (("network", 1.0), ("all", 1.0))]
rows = []
for (pa, fa), (pb, fb) in pairs:
    a, b = col(pa, fa), col(pb, fb)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    rows.append(dict(A=f"{pa}@{fa}", B=f"{pb}@{fb}", hit1_A=a.mean(), hit1_B=b.mean(), A_only=n10, B_only=n01, p=p))
out = pd.DataFrame(rows); print(out.round(4).to_string(index=False))
out.to_csv(f.replace("_per_item.csv", "_tests.csv"), index=False)

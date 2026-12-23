"""Pairwise column scorers. Each returns an |A| x |B| matrix of scores in [0, 1] for two tables."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .profile import ColumnProfile, Embedder


def _cos(EA, EB):
    return np.clip(EA @ EB.T, 0, 1)


def emb_scores(A: list[ColumnProfile], B: list[ColumnProfile], emb: Embedder, with_values: bool) -> np.ndarray:
    EA = emb.encode([p.serialize(with_values) for p in A])
    EB = emb.encode([p.serialize(with_values) for p in B])
    return _cos(EA, EB)


def overlap_scores(A, B) -> np.ndarray:
    """Containment-style overlap: |Va ∩ Vb| / min(|Va|, |Vb|)."""
    M = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if a.values and b.values:
                M[i, j] = len(a.values & b.values) / min(len(a.values), len(b.values))
    return M


def type_compat(A, B) -> np.ndarray:
    return np.array([[1.0 if a.is_numeric == b.is_numeric else 0.0 for b in B] for a in A])


def evidence(A, B, emb: Embedder) -> dict[str, np.ndarray]:
    """All evidence channels for a table pair (used by our scorer and by explanations)."""
    return {
        "name": emb_scores(A, B, emb, with_values=False),
        "serial": emb_scores(A, B, emb, with_values=True),
        "overlap": overlap_scores(A, B),
        "type": type_compat(A, B),
    }


def combine(ev: dict[str, np.ndarray], w=None) -> np.ndarray:
    """Default unsupervised combination (fixed before looking at test domains):
    max of the name and name+values embedding similarities, nudged by value overlap,
    and zeroed when the numeric/textual types disagree."""
    base = np.maximum(ev["name"], ev["serial"])
    s = 0.8 * base + 0.2 * ev["overlap"]
    return s * (0.5 + 0.5 * ev["type"])


# ------------- Valentine baselines -------------

def valentine_matrix(dfA: pd.DataFrame, dfB: pd.DataFrame, matcher_name: str) -> np.ndarray:
    from valentine import valentine_match
    import valentine.algorithms as VA
    m = {
        "coma": lambda: VA.Coma(use_instances=False),
        "coma_inst": lambda: VA.Coma(use_instances=True),
        "cupid": lambda: VA.Cupid(),
        "simflood": lambda: VA.SimilarityFlooding(),
        "distribution": lambda: VA.DistributionBased(),
        "jaccard": lambda: VA.JaccardDistanceMatcher(),
    }[matcher_name]()
    r = valentine_match([dfA, dfB], m, df_names=["A", "B"])
    ia = {c: i for i, c in enumerate(dfA.columns)}
    ib = {c: j for j, c in enumerate(dfB.columns)}
    M = np.zeros((len(ia), len(ib)))
    for cp, s in r.items():
        if cp.source_table == "A":
            M[ia[cp.source_column], ib[cp.target_column]] = max(M[ia[cp.source_column], ib[cp.target_column]], s)
        else:
            M[ia[cp.target_column], ib[cp.source_column]] = max(M[ia[cp.target_column], ib[cp.source_column]], s)
    return np.clip(M, 0, 1)

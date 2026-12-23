"""Budgeted, consistency-guided verification loop (plan -> verify -> propagate -> self-correct).

policy:
  'network'   : priority = (boundary uncertainty + disagreement flag) * impact, where disagreement = the
                independent pairwise decision and the network decision differ for this pair, and
                impact = mean size of the two clusters the verdict would join or separate. Re-planned after
                every batch (verdicts change clusters and therefore priorities).
  'margin'    : priority = boundary uncertainty only (no network signal, no impact) - ablation.
  'random'    : uniform over candidates (seeded).
  'topscore'  : highest base score first.
propagate=False : verdicts only constrain their own pair; must-links are not used to merge clusters and
                  the final output for unqueried pairs falls back to the pairwise decision (ablation H3).
self_correct    : a must-link that cannot be honoured (1:1 or cannot-link conflict) is re-asked once with the
                  conflicting cluster shown (counts against the budget).
"""
from __future__ import annotations
import numpy as np
from .network import ScoreGraph, network_decide, pairwise_decide


def _soft(s, match, eps, c):
    """eps: symmetric error rate (float), or (fpr, fnr) measured on dev for an asymmetric verifier.
    Log-likelihood ratio of the verdict, divided by the calibrator slope c, shifts logit(score)."""
    s = min(max(s, 1e-4), 1 - 1e-4)
    if isinstance(eps, (tuple, list)):
        fpr, fnr = eps
        llr = np.log((1 - fnr) / fpr) if match else np.log(fnr / (1 - fpr))
    else:
        llr = (1 if match else -1) * np.log((1 - eps) / eps)
    lo = np.log(s / (1 - s)) + llr / c
    return float(1 / (1 + np.exp(-lo)))


def _set(G, a, b, v):
    (ti, ci), (tj, cj) = sorted([a, b])
    G.S[(ti, tj)][ci, cj] = v


def candidates(G: ScoreGraph, top_k: int = 3, min_score: float = 0.05):
    """Per table pair, each column's top-k partners in the other table (both directions)."""
    C = set()
    for (ti, tj), M in G.S.items():
        for ci in range(M.shape[0]):
            for cj in np.argsort(-M[ci])[:top_k]:
                if M[ci, cj] >= min_score:
                    C.add(frozenset({(ti, ci), (tj, int(cj))}))
        for cj in range(M.shape[1]):
            for ci in np.argsort(-M[:, cj])[:top_k]:
                if M[ci, cj] >= min_score:
                    C.add(frozenset({(ti, int(ci)), (tj, cj)}))
    return sorted(C, key=lambda l: tuple(sorted(l)))


def run(G: ScoreGraph, tau: float, ask, budget: int, policy: str = "network", batch: int = 5,
        propagate: bool = True, self_correct: bool = True, seed: int = 0, log=None,
        mode: str = "hard", eps: float = 0.1, cal_coef: float = 1.0):
    """mode='hard': verdicts are must/cannot-link constraints (expert-oracle assumption).
    mode='soft': each verdict Bayes-updates its edge with error rate eps (noisy-oracle assumption). With a
    Platt calibrator logit(p) = c*logit(s) + b fitted on dev, the posterior maps back to score space as
    logit(s') = logit(s) +/- log((1-eps)/eps) / c, so with no verdicts the output equals the no-LLM network."""
    import copy
    from .calibrate import bayes_update
    if mode == "soft":
        G = copy.deepcopy(G)
    """ask(a, b, context) -> {'match': bool|None, 'confidence': float}. Returns (links, trace)."""
    rng = np.random.default_rng(seed)
    cand = candidates(G)
    verdict: dict = {}
    spent, trace, reasked = 0, [], set()
    pw = pairwise_decide(G, tau)

    def solve():
        cons = {k: v for k, v in verdict.items() if v is not None} if mode == "hard" else {}
        if propagate:
            return network_decide(G, tau, constraints=cons, return_clusters=True)
        # no propagation: each table pair decided independently on the (soft-updated) scores, so a
        # verdict can only change the decision of its own table pair
        links = set(pairwise_decide(G, tau)) if mode == "soft" else set(pw)
        for k, v in cons.items():
            (links.add if v else links.discard)(k)
        return links, None

    links, clusters = solve()
    while spent < budget:
        open_ = [l for l in cand if l not in verdict]
        if not open_:
            break
        if policy == "random":
            pick = [open_[i] for i in rng.permutation(len(open_))[:batch]]
        else:
            if clusters is not None:
                where = {n: i for i, C in enumerate(clusters) for n in C}
                size = {i: len(C) for i, C in enumerate(clusters)}
            pri = []
            for l in open_:
                a, b = tuple(l)
                s = G.score(a, b)
                if policy == "topscore":
                    p = s
                else:
                    u = 1.0 - min(1.0, abs(s - tau) / max(tau, 1 - tau))
                    if policy == "margin":
                        p = u
                    else:
                        dis = float((l in pw) != (l in links))
                        imp = 0.5 * (size[where[a]] + size[where[b]]) if clusters is not None else 1.0
                        p = (u + dis) * imp
                pri.append((-p, tuple(sorted(l))))
            pri.sort()
            pick = [frozenset(x[1]) for x in pri[:batch]]
        for l in pick:
            if spent >= budget:
                break
            a, b = tuple(sorted(l))
            r = ask(a, b, None)
            spent += 1
            verdict[l] = r.get("match")
            trace.append({"step": spent, "a": a, "b": b, "score": G.score(a, b), "verdict": r.get("match"),
                          "confidence": r.get("confidence"), "reask": False})
            if mode == "soft" and r.get("match") is not None:
                _set(G, a, b, _soft(G.score(a, b), bool(r["match"]), eps, cal_coef))
        links, clusters = solve()
        if self_correct and propagate:
            # must-links the solver could not honour -> conflicts
            for l, v in list(verdict.items()):
                if v is not None and (v is True) != (l in links) and l not in reasked and spent < budget:
                    a, b = tuple(sorted(l))
                    reasked.add(l)
                    r = ask(a, b, "conflict")
                    spent += 1
                    verdict[l] = r.get("match")
                    trace.append({"step": spent, "a": a, "b": b, "score": G.score(a, b), "verdict": r.get("match"),
                                  "confidence": r.get("confidence"), "reask": True})
                    if mode == "soft" and r.get("match") is not None:
                        _set(G, a, b, _soft(G.score(a, b), bool(r["match"]), eps, cal_coef))
            links, clusters = solve()
    return links, trace

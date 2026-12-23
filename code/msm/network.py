"""No-merge column graph and network-level (multi-source) inference.

Nodes = (table, column); no two columns are ever merged by name. A pairwise scorer gives a score for
every cross-table column pair. Two decision procedures over the *same* scores:

  pairwise_decide : each table pair decided independently (greedy 1:1 above threshold tau). This is how
                    pairwise matchers are normally used; its output can violate transitivity.
  network_decide  : constrained agglomerative clustering. Clusters are candidate real-world attributes;
                    a cluster may hold at most one column per table (1:1 integrity constraint), and two
                    clusters merge only if their *average* cross score is >= tau (cycle-consistency:
                    a merge needs support from all member pairs). Output links = all within-cluster pairs.
For two tables both procedures coincide (greedy 1:1).
"""
from __future__ import annotations
import itertools
import numpy as np

Node = tuple  # (table_index, column_index)


class ScoreGraph:
    def __init__(self, sizes: list[int]):
        self.sizes = sizes
        self.S: dict[tuple[int, int], np.ndarray] = {}  # (ti<tj) -> matrix

    def set(self, ti, tj, M):
        if ti < tj:
            self.S[(ti, tj)] = M
        else:
            self.S[(tj, ti)] = M.T

    def score(self, a: Node, b: Node) -> float:
        (ti, ci), (tj, cj) = a, b
        if ti == tj:
            return 0.0
        if ti < tj:
            return float(self.S[(ti, tj)][ci, cj])
        return float(self.S[(tj, ti)][cj, ci])

    def edges(self, min_score: float = 0.0):
        out = []
        for (ti, tj), M in self.S.items():
            idx = np.argwhere(M > min_score)
            for ci, cj in idx:
                out.append((float(M[ci, cj]), (ti, int(ci)), (tj, int(cj))))
        out.sort(key=lambda e: (-e[0], e[1], e[2]))
        return out


def pairwise_decide(G: ScoreGraph, tau: float) -> set[frozenset]:
    links = set()
    for (ti, tj), M in G.S.items():
        used_i, used_j = set(), set()
        order = np.dstack(np.unravel_index(np.argsort(-M, axis=None, kind="stable"), M.shape))[0]
        for ci, cj in order:
            if M[ci, cj] < tau:
                break
            if ci in used_i or cj in used_j:
                continue
            used_i.add(ci); used_j.add(cj)
            links.add(frozenset({(ti, int(ci)), (tj, int(cj))}))
    return links


def network_decide(G: ScoreGraph, tau: float, constraints: dict | None = None, return_clusters=False):
    """constraints: optional {frozenset({a,b}): True/False} hard must-link / cannot-link verdicts
    (e.g. from a verifier). Must-links are merged first (if consistent with the 1:1 constraint);
    cannot-links block any merge that would put both nodes in one cluster."""
    parent, members, tables = {}, {}, {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t, n in enumerate(G.sizes):
        for c in range(n):
            parent[(t, c)] = (t, c); members[(t, c)] = [(t, c)]; tables[(t, c)] = {t}

    cannot = {k for k, v in (constraints or {}).items() if v is False}

    def blocked(ra, rb):
        if tables[ra] & tables[rb]:
            return True
        if cannot:
            for x in members[ra]:
                for y in members[rb]:
                    if frozenset({x, y}) in cannot:
                        return True
        return False

    def merge(ra, rb):
        if len(members[ra]) < len(members[rb]):
            ra, rb = rb, ra
        parent[rb] = ra
        members[ra] += members.pop(rb)
        tables[ra] |= tables.pop(rb)

    for k, v in (constraints or {}).items():
        if v is True:
            a, b = tuple(k)
            ra, rb = find(a), find(b)
            if ra != rb and not blocked(ra, rb):
                merge(ra, rb)

    for s, a, b in G.edges(min_score=0.0):
        if s < tau:
            break
        ra, rb = find(a), find(b)
        if ra == rb or blocked(ra, rb):
            continue
        link = np.mean([G.score(x, y) for x in members[ra] for y in members[rb]])
        if link >= tau:
            merge(ra, rb)

    clusters = [m for r, m in members.items()]
    links = set()
    for m in clusters:
        for x, y in itertools.combinations(m, 2):
            links.add(frozenset({x, y}))
    return (links, clusters) if return_clusters else links


def gold_links(identities: list[dict], columns: list[list[str]]) -> set[frozenset]:
    """identities[t][col] -> label. Two columns in different tables match iff labels are equal."""
    by_label = {}
    for t, (ident, cols) in enumerate(zip(identities, columns)):
        for c, name in enumerate(cols):
            lab = ident.get(name)
            if lab is not None:
                by_label.setdefault(lab, []).append((t, c))
    gold = set()
    for nodes in by_label.values():
        for x, y in itertools.combinations(nodes, 2):
            if x[0] != y[0]:
                gold.add(frozenset({x, y}))
    return gold


def prf(pred: set, gold: set, labelled: set | None = None) -> dict:
    """labelled: optional set of nodes that have a gold label; predictions touching an unlabelled node
    are ignored (neither TP nor FP)."""
    if labelled is not None:
        pred = {l for l in pred if all(n in labelled for n in l)}
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "n_pred": len(pred), "n_gold": len(gold), "precision": p, "recall": r, "f1": f}


def transitivity_violations(links: set[frozenset]) -> float:
    """Fraction of 2-paths a-b-c (a,c in different tables) whose closing link a-c is missing."""
    adj = {}
    for l in links:
        a, b = tuple(l)
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    paths = viol = 0
    for b, nb in adj.items():
        for a, c in itertools.combinations(sorted(nb), 2):
            if a[0] == c[0]:
                viol += 1; paths += 1  # two columns of one table linked to the same column: 1:1 breach
                continue
            paths += 1
            if frozenset({a, c}) not in links:
                viol += 1
    return viol / paths if paths else 0.0

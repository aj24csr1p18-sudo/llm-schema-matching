"""Dataset loaders. All loaders return Table objects and a ground-truth identity map.

Valentine (Koutras et al., ICDE 2021; Zenodo 10.5281/zenodo.5084605, CC BY 4.0).
GDC benchmark (Liu et al., PVLDB 2025; from VIDA-NYU/data-harmonization-benchmark).
"""
from __future__ import annotations
import json, os, re, glob, random
from dataclasses import dataclass, field
import pandas as pd

VALENTINE_ROOT = os.environ.get("VALENTINE_ROOT", "/tmp/data/valentine/raw/Valentine-datasets")
GDC_ROOT = os.environ.get("GDC_ROOT", "/tmp/data/gdc/GDC_new")


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    # column -> identity label (ground truth concept); None = unknown/unlabelled
    identity: dict = field(default_factory=dict)


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, dtype=str, keep_default_na=False, na_values=[""])


def strip_common_prefix(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Remove a table-level prefix shared by *all* column names (e.g. 'prospect_').
    Unsupervised, applied identically to every method. Returns (df, removed_prefix)."""
    cols = list(df.columns)
    if len(cols) < 2:
        return df, ""
    p = os.path.commonprefix(cols)
    m = re.match(r"^(.*[_\.\- ])", p)
    if not m:
        return df, ""
    p = m.group(1)
    if any(len(c) <= len(p) for c in cols):
        return df, ""
    return df.rename(columns={c: c[len(p):] for c in cols}), p


# ---------------- Valentine: original pairwise benchmark ----------------

def valentine_pairs(domain: str, scenario: str | None = None):
    """Yield (pair_id, scenario, dir) for a Valentine domain (TPC-DI, OpenData, ChEMBL, Wikidata, Magellan)."""
    base = os.path.join(VALENTINE_ROOT, domain)
    if domain == "Magellan":
        for d in sorted(os.listdir(base)):
            yield d, "Magellan", os.path.join(base, d)
        return
    if domain == "Wikidata":
        base = os.path.join(base, "Musicians")
        for d in sorted(os.listdir(base)):
            yield d, d.split("_")[-1], os.path.join(base, d)
        return
    for sc in sorted(os.listdir(base)):
        if scenario and sc != scenario:
            continue
        for d in sorted(os.listdir(os.path.join(base, sc))):
            yield d, sc, os.path.join(base, sc, d)


def load_valentine_pair(pair_dir: str, strip_prefix: bool = True):
    src = glob.glob(os.path.join(pair_dir, "*source.csv"))[0]
    tgt = glob.glob(os.path.join(pair_dir, "*target.csv"))[0]
    mp = glob.glob(os.path.join(pair_dir, "*mapping.json"))[0]
    s, t = read_csv(src), read_csv(tgt)
    matches = json.load(open(mp))["matches"]
    gt = [(m["source_column"], m["target_column"]) for m in matches]
    smap, tmap = {}, {}
    if strip_prefix:
        s, ps = strip_common_prefix(s)
        t, pt = strip_common_prefix(t)
        smap = {c: c[len(ps):] for c in s.columns}  # identity after rename
        gt = [(a[len(ps):] if ps and a.startswith(ps) else a, b[len(pt):] if pt and b.startswith(pt) else b) for a, b in gt]
    return s, t, gt


# ---------------- Valentine-MS: multi-source networks ----------------

def valentine_ms_pool(domain: str, strip_prefix: bool = True) -> list[Table]:
    """All *target* tables of the Unionable scenario of a domain. Each target column's identity is the
    source (original) column it is mapped to in the Valentine ground truth. Target columns without a
    mapping are dropped (documented limitation)."""
    pool = []
    for pid, sc, d in valentine_pairs(domain, "Unionable"):
        tgt = glob.glob(os.path.join(d, "*target.csv"))[0]
        mp = glob.glob(os.path.join(d, "*mapping.json"))[0]
        t = read_csv(tgt)
        ident = {m["target_column"]: m["source_column"] for m in json.load(open(mp))["matches"]}
        t = t[[c for c in t.columns if c in ident]]
        if strip_prefix:
            t2, p = strip_common_prefix(t)
            ident = {c[len(p):] if p else c: v for c, v in ident.items()}
            t = t2
        pool.append(Table(name=pid, df=t, identity=ident))
    return pool


def sample_network(pool: list[Table], k: int, seed: int) -> list[Table]:
    rng = random.Random(seed)
    return rng.sample(pool, k)


# ---------------- GDC ----------------

def load_gdc(strip_prefix: bool = False):
    """Returns (sources: list[Table], target: Table, gt: dict[(study, col)] -> set(target cols))."""
    sources, gt, target = [], {}, None
    for study in sorted(os.listdir(GDC_ROOT)):
        d = os.path.join(GDC_ROOT, study)
        if not os.path.isdir(d) or study.startswith("."):
            continue
        s = read_csv(os.path.join(d, "source.csv"))
        if target is None:
            target = Table("GDC", read_csv(os.path.join(d, "target.csv")))
        g = pd.read_csv(os.path.join(d, "groundtruth.csv"), dtype=str)
        for a, b in zip(g["source"], g["target"]):
            gt.setdefault((study, a), set()).add(b)
        sources.append(Table(study, s))
    return sources, target, gt

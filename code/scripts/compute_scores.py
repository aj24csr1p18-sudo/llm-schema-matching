"""Compute and cache pairwise score matrices for every table pair in a Valentine-MS pool.
Usage: python scripts/compute_scores.py DOMAIN METHOD [METHOD ...]
Output: results/scores/{DOMAIN}/{METHOD}.pkl  {(name_i, name_j): matrix (cols_i x cols_j)}"""
import sys, os, time, pickle, itertools, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ProcessPoolExecutor
from msm.data import valentine_ms_pool
from msm.profile import profile_table, Embedder
from msm import scorers

OUT = "results/scores"
_POOL = None


def _init(domain):
    global _POOL
    _POOL = {t.name: t for t in valentine_ms_pool(domain)}


def _valentine_job(args):
    a, b, method = args
    t0 = time.time()
    M = scorers.valentine_matrix(_POOL[a].df, _POOL[b].df, method)
    return (a, b), M, time.time() - t0


def main(domain, methods):
    os.makedirs(f"{OUT}/{domain}", exist_ok=True)
    pool = valentine_ms_pool(domain)
    names = [t.name for t in pool]
    pairs = list(itertools.combinations(names, 2))
    for method in methods:
        path = f"{OUT}/{domain}/{method}.pkl"
        if os.path.exists(path):
            print("exists", path); continue
        t0 = time.time(); res = {}; timing = {}
        if method.startswith("valentine_"):
            mname = method[len("valentine_"):]
            with ProcessPoolExecutor(4, initializer=_init, initargs=(domain,)) as ex:
                for key, M, dt in ex.map(_valentine_job, [(a, b, mname) for a, b in pairs], chunksize=4):
                    res[key] = M; timing[key] = dt
        else:
            emb = Embedder(os.environ.get("MSM_EMB", "sentence-transformers/all-mpnet-base-v2"))
            prof = {t.name: profile_table(t.name, t.df) for t in pool}
            for a, b in pairs:
                t1 = time.time()
                ev = scorers.evidence(prof[a], prof[b], emb)
                if method == "ours_evid":
                    M = scorers.combine(ev)
                elif method in ev:
                    M = ev[method]
                else:
                    raise ValueError(method)
                res[(a, b)] = M; timing[(a, b)] = time.time() - t1
            emb.save()
        pickle.dump({"scores": res, "timing": timing, "columns": {t.name: list(t.df.columns) for t in pool}}, open(path, "wb"))
        print(domain, method, f"{time.time()-t0:.1f}s", len(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])

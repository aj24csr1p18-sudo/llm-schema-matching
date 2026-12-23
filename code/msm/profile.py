"""Column profiles: cleaned names, deterministic value samples, value sets, embeddings (cached)."""
from __future__ import annotations
import hashlib, os, re, pickle
import numpy as np
import pandas as pd

CACHE_DIR = os.environ.get("MSM_CACHE", "/tmp/work/cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def clean_name(c: str) -> str:
    c = re.sub(r"([a-z])([A-Z])", r"\1 \2", c)
    c = re.sub(r"[_\.\-\(\)/]+", " ", c)
    return re.sub(r"\s+", " ", c).strip().lower()


class ColumnProfile:
    __slots__ = ("table", "column", "name", "values", "top_values", "is_numeric", "num_stats")

    def __init__(self, table: str, column: str, series: pd.Series, n_rows: int = 1000, n_top: int = 10, seed: int = 0):
        self.table, self.column = table, column
        self.name = clean_name(column)
        s = series.dropna()
        if len(s) > n_rows:
            s = s.sample(n=n_rows, random_state=seed)
        s = s.astype(str).str.strip()
        s = s[s != ""]
        self.values = set(s.str.lower().unique().tolist())
        vc = s.value_counts()
        # deterministic: most frequent, ties broken lexicographically
        top = sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:n_top]
        self.top_values = [v for v, _ in top]
        num = pd.to_numeric(s, errors="coerce")
        frac = float(num.notna().mean()) if len(s) else 0.0
        self.is_numeric = frac > 0.9
        if self.is_numeric and num.notna().any():
            n = num.dropna().to_numpy(dtype=float)
            self.num_stats = np.array([n.mean(), n.std(), np.median(n), n.min(), n.max()])
        else:
            self.num_stats = None

    def serialize(self, with_values: bool = True) -> str:
        if not with_values:
            return self.name
        vals = ", ".join(v[:40] for v in self.top_values)
        return f"{self.name}: {vals}"


def profile_table(name: str, df: pd.DataFrame, seed: int = 0) -> list[ColumnProfile]:
    return [ColumnProfile(name, c, df[c], seed=seed) for c in df.columns]


class Embedder:
    """Sentence-transformer embeddings with an on-disk cache keyed by (model, text)."""

    def __init__(self, model: str = "sentence-transformers/all-mpnet-base-v2"):
        self.model_name = model
        self._model = None
        self.path = os.path.join(CACHE_DIR, "emb_" + hashlib.md5(model.encode()).hexdigest()[:10] + ".pkl")
        self.cache = pickle.load(open(self.path, "rb")) if os.path.exists(self.path) else {}
        self.dirty = False

    def encode(self, texts: list[str]) -> np.ndarray:
        miss = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if miss:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                import torch
                torch.manual_seed(0)
                self._model = SentenceTransformer(self.model_name, device="cpu")
            E = self._model.encode(miss, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            for t, e in zip(miss, E):
                self.cache[t] = e.astype(np.float32)
            self.dirty = True
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 1))

    def save(self):
        if self.dirty:
            tmp = self.path + ".tmp"
            pickle.dump(self.cache, open(tmp, "wb"))
            os.replace(tmp, self.path)
            self.dirty = False

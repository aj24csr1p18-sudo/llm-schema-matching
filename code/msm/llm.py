"""Claude verifier: one structured-output call per column pair. Every call is cached on disk (so reruns
are reproducible and free) and logged with model, tokens, latency and refusal/fallback flags.
Requires ANTHROPIC_API_KEY (or another credential the SDK resolves). Model via MSM_LLM_MODEL."""
from __future__ import annotations
import hashlib, json, os, time
import numpy as np

MODEL = os.environ.get("MSM_LLM_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("MSM_LLM_EFFORT", "low")
CACHE = os.environ.get("MSM_LLM_CACHE", "/tmp/work/cache/llm_calls.jsonl")

SYSTEM = (
    "You verify schema matches between columns of different data sources. "
    "Two columns match if they record the same real-world attribute (same meaning and unit), "
    "even if names, formats or the sets of rows differ. Use only the evidence given. "
    "Answer with the JSON schema provided. In cited_evidence list only the evidence fields "
    "that actually decided your answer."
)

# v2 (designed on the DEV domain only, after inspecting dev errors of v1): the small models accepted
# near-duplicate attributes whose values overlap (e.g. NumberCars vs NumberCreditCards).
SYSTEM_V2 = (
    "You verify schema matches between columns of different data sources. "
    "Two columns match only if they record the same real-world attribute with the same meaning. "
    "Be strict. Overlapping values, similar numeric ranges or the same data type are NOT sufficient on their own: "
    "many different attributes share values (counts, codes, flags, years, small integers, identifiers). "
    "First work out what each column name denotes, expanding abbreviations; use the values to resolve "
    "abbreviations or confirm the meaning. If the two names denote different things, the columns do not match, "
    "even when their values overlap. Use only the evidence given. "
    "Answer with the JSON schema provided. In cited_evidence list only the evidence fields "
    "that actually decided your answer."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "match": {"type": "boolean"},
        "confidence": {"type": "number"},
        "cited_evidence": {"type": "array", "items": {"type": "string",
                           "enum": ["names", "values", "value_overlap", "numeric_stats", "types", "cluster_context"]}},
        "reason": {"type": "string"},
    },
    "required": ["match", "confidence", "cited_evidence", "reason"],
    "additionalProperties": False,
}


def evidence_card(pa, pb, overlap: float, cluster_ctx: str | None = None, drop: tuple = ()) -> str:
    """Deterministic evidence card for a pair of ColumnProfiles. `drop` removes fields (faithfulness tests)."""
    def side(p, tag):
        lines = []
        if "names" not in drop:
            lines.append(f"{tag} column name: {p.column} (source: {p.table})")
        if "values" not in drop:
            lines.append(f"{tag} sample values: {', '.join(v[:60] for v in p.top_values) or '(none)'}")
        if "types" not in drop:
            lines.append(f"{tag} type: {'numeric' if p.is_numeric else 'text'}")
        if "numeric_stats" not in drop and p.num_stats is not None:
            m, s, med, lo, hi = p.num_stats
            lines.append(f"{tag} numeric stats: mean={m:.4g} std={s:.4g} median={med:.4g} min={lo:.4g} max={hi:.4g}")
        return "\n".join(lines)
    parts = [side(pa, "A"), side(pb, "B")]
    if "value_overlap" not in drop:
        parts.append(f"value_overlap (shared distinct values / smaller set): {overlap:.3f}")
    if cluster_ctx and "cluster_context" not in drop:
        parts.append(f"cluster_context: {cluster_ctx}")
    parts.append("Question: do column A and column B record the same real-world attribute?")
    return "\n\n".join(parts)


class ClaudeVerifier:
    def __init__(self, model: str = MODEL, effort: str = EFFORT):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort
        self.cache = {}
        if os.path.exists(CACHE):
            for line in open(CACHE):
                r = json.loads(line)
                self.cache[r["key"]] = r
        self.calls = self.cached_hits = 0
        self.in_tok = self.out_tok = 0

    def _key(self, card):
        return hashlib.sha256(f"{self.model}|{self.effort}|{SYSTEM}|{card}".encode()).hexdigest()

    def verify(self, card: str) -> dict:
        k = self._key(card)
        if k in self.cache:
            self.cached_hits += 1
            r = self.cache[k]
        else:
            t0 = time.time()
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=2048, system=SYSTEM,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": card}],
            )
            fallback_ran = any(getattr(it, "type", "") == "fallback_message" for it in (resp.usage.iterations or []))
            if resp.stop_reason == "refusal":
                out = {"match": None, "confidence": 0.0, "cited_evidence": [], "reason": "refusal"}
            else:
                text = next(b.text for b in resp.content if b.type == "text")
                out = json.loads(text)
            r = {"key": k, "model": self.model, "served_by": resp.model, "fallback": fallback_ran,
                 "effort": self.effort, "stop_reason": resp.stop_reason, "card": card, "out": out,
                 "in_tokens": resp.usage.input_tokens, "out_tokens": resp.usage.output_tokens,
                 "latency_s": time.time() - t0, "ts": time.time()}
            with open(CACHE, "a") as f:
                f.write(json.dumps(r) + "\n")
            self.cache[k] = r
            self.calls += 1
        self.in_tok += r["in_tokens"]; self.out_tok += r["out_tokens"]
        return r["out"]


class SimulatedOracle:
    """Ground-truth oracle with symmetric error rate p (seeded). Used ONLY for clearly labelled
    simulation experiments (as in the matching-network literature), never reported as an LLM result."""
    def __init__(self, gold: set, p_err: float, seed: int, sticky: bool = False):
        self.gold, self.p, self.rng = gold, p_err, np.random.default_rng(seed)
        self.calls, self.sticky, self.memo = 0, sticky, {}

    def verify_pair(self, a, b) -> dict:
        """sticky=True: re-asking the same pair returns the same (possibly wrong) answer, i.e. fully
        correlated errors (a pessimistic model of an LLM); sticky=False: independent errors."""
        self.calls += 1
        key = frozenset({a, b})
        truth = key in self.gold
        if self.sticky and key in self.memo:
            return self.memo[key]
        ans = truth if self.rng.random() >= self.p else (not truth)
        out = {"match": ans, "confidence": 1.0 - self.p, "cited_evidence": [], "reason": "simulated"}
        self.memo[key] = out
        return out


RERANK_SYSTEM = (
    "You map a column from a biomedical study table to the GDC (Genomic Data Commons) data dictionary. "
    "Choose the single candidate attribute that records the same information, or 'none' if no candidate does. "
    "Use only the evidence given. Answer with the JSON schema provided."
)


def rerank_card(p, cands, ctx: str | None = None) -> tuple[str, dict]:
    lines = [f"Source column: {p.column} (study: {p.table})",
             f"Sample values: {', '.join(v[:60] for v in p.top_values) or '(none)'}", "", "Candidates:"]
    for i, c in enumerate(cands):
        lines.append(f"[{i}] {c.column}: {', '.join(v[:40] for v in c.top_values[:8]) or '(no values)'}")
    if ctx:
        lines += ["", f"Context: {ctx}"]
    schema = {"type": "object", "properties": {
        "choice": {"type": "integer", "minimum": -1, "maximum": len(cands) - 1},
        "confidence": {"type": "number"}, "reason": {"type": "string"}},
        "required": ["choice", "confidence", "reason"], "additionalProperties": False}
    lines += ["", "Return choice = candidate index, or -1 for none."]
    return "\n".join(lines), schema


class ClaudeReranker(ClaudeVerifier):
    def rerank(self, p, cands, ctx=None) -> dict:
        card, schema = rerank_card(p, cands, ctx)
        k = self._key("RERANK|" + card)
        if k in self.cache:
            self.cached_hits += 1; r = self.cache[k]
        else:
            t0 = time.time()
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=2048, system=RERANK_SYSTEM,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": card}])
            fb = any(getattr(it, "type", "") == "fallback_message" for it in (resp.usage.iterations or []))
            out = ({"choice": -1, "confidence": 0.0, "reason": "refusal"} if resp.stop_reason == "refusal"
                   else json.loads(next(b.text for b in resp.content if b.type == "text")))
            r = {"key": k, "model": self.model, "served_by": resp.model, "fallback": fb, "effort": self.effort,
                 "stop_reason": resp.stop_reason, "card": card, "out": out, "in_tokens": resp.usage.input_tokens,
                 "out_tokens": resp.usage.output_tokens, "latency_s": time.time() - t0, "ts": time.time()}
            with open(CACHE, "a") as f:
                f.write(json.dumps(r) + "\n")
            self.cache[k] = r; self.calls += 1
        self.in_tok += r["in_tokens"]; self.out_tok += r["out_tokens"]
        return r["out"]


class SimulatedReranker:
    """Picks a gold candidate (if one is in the list) with prob 1-p, else a uniformly random wrong one.
    SIMULATION ONLY."""
    def __init__(self, p_err, seed):
        self.p, self.rng, self.calls = p_err, np.random.default_rng(seed), 0

    def rerank_gold(self, cand_names, gold) -> dict:
        self.calls += 1
        good = [i for i, c in enumerate(cand_names) if c in gold]
        bad = [i for i in range(len(cand_names)) if i not in good]
        if good and self.rng.random() >= self.p:
            return {"choice": good[0], "confidence": 1 - self.p}
        if not bad:
            return {"choice": good[0] if good else -1, "confidence": 1 - self.p}
        return {"choice": int(self.rng.choice(bad)), "confidence": 1 - self.p}

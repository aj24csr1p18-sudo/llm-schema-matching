"""Claude verifier/reranker with the same interface as msm.local_llm.LocalLLM.
Selected in the run scripts when MSM_LOCAL_MODEL starts with "claude-" (e.g. claude-opus-5-6).

Design choices, all fixed before any test-domain call and identical for every Claude run:
* Same prompts (SYSTEM / SYSTEM_V2 via MSM_PROMPT, RERANK_SYSTEM), same evidence cards, same JSON schemas.
* Structured output via output_config.format (json_schema); thinking is adaptive (always on for Opus 5.6),
  depth fixed by MSM_CLAUDE_EFFORT (default "medium", the model's API default). Sampling parameters are not
  accepted by the model, so decoding is not greedy; the on-disk cache makes every reported run replayable.
* NO server-side model fallback: a refusal is recorded as "no answer" (match=None) rather than answered by a
  different model, so every verdict in the paper comes from the single named model version.
* Every call is cached/logged (same JSONL format as LocalLLM) with served model id, stop reason, token usage
  and latency; the cache key includes model, effort and the full system prompt.
"""
from __future__ import annotations
import hashlib, json, os, time
from .llm import SYSTEM, SYSTEM_V2, SCHEMA, RERANK_SYSTEM, rerank_card
from .local_llm import PROMPT

EFFORT = os.environ.get("MSM_CLAUDE_EFFORT", "medium")
CACHE = os.environ.get("MSM_CLAUDE_CACHE", "/tmp/work/cache/claude_calls.jsonl")
MAX_TOK = int(os.environ.get("MSM_CLAUDE_MAXTOK", "4096"))
BUDGET = float(os.environ.get("MSM_CLAUDE_BUDGET_USD", "18"))   # hard stop on total logged spend
PRICE = {"claude-opus-5-6": (4e-6, 20e-6), "claude-sonnet-5-6": (2e-6, 10e-6)}   # $/token, list prices


def _strict(schema):
    """Structured outputs require additionalProperties:false on objects."""
    s = json.loads(json.dumps(schema))
    def fix(o):
        if isinstance(o, dict):
            if o.get("type") == "object":
                o.setdefault("additionalProperties", False)
            for v in o.values():
                fix(v)
        elif isinstance(o, list):
            for v in o:
                fix(v)
    fix(s)
    return s


class ClaudeLLM:
    def __init__(self, model: str, cache: str = CACHE, client=None):
        self.model, self.effort, self.cache_path = model, EFFORT, cache
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=8)
        self.client = client
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        self.cache = {}
        if os.path.exists(cache):
            for line in open(cache):
                r = json.loads(line); self.cache[r["key"]] = r
        self.calls = self.cached_hits = self.refusals = 0
        self.in_tok = self.out_tok = 0
        self.latency = 0.0

    def _key(self, system, card):
        return hashlib.sha256(f"{self.model}|{self.effort}|{system}|{card}".encode()).hexdigest()

    def _call(self, system, card, schema, fallback_out):
        k = self._key(system, card)
        if k in self.cache:
            self.cached_hits += 1; r = self.cache[k]
        else:
            pi, po = PRICE.get(self.model, (4e-6, 20e-6))
            spent = sum(x["in_tokens"] * pi + x["out_tokens"] * po for x in self.cache.values() if x["model"] == self.model)
            if spent >= BUDGET:
                raise RuntimeError(f"Claude budget reached: ${spent:.2f} of ${BUDGET:.2f} logged; stopping")
            t0 = time.time()
            resp = self.client.messages.create(
                model=self.model, max_tokens=MAX_TOK, system=system,
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": _strict(schema)}},
                messages=[{"role": "user", "content": card}])
            texts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
            parse_ok = False
            if resp.stop_reason == "refusal":
                out = dict(fallback_out, reason="refusal"); self.refusals += 1
            else:
                try:
                    out = json.loads(texts[-1]); parse_ok = True
                except Exception:
                    out = dict(fallback_out)
            u = resp.usage
            r = {"key": k, "model": self.model, "served_by": resp.model, "effort": self.effort,
                 "finish": resp.stop_reason, "parse_ok": parse_ok, "system": system[:40], "card": card,
                 "out": out, "raw": texts[-1] if texts else None,
                 "in_tokens": u.input_tokens, "out_tokens": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "latency_s": time.time() - t0, "ts": time.time()}
            with open(self.cache_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            self.cache[k] = r; self.calls += 1; self.latency += r["latency_s"]
        self.in_tok += r["in_tokens"]; self.out_tok += r["out_tokens"]
        return r["out"]

    def verify(self, card: str) -> dict:
        return self._call(SYSTEM_V2 if PROMPT == "v2" else SYSTEM, card, SCHEMA,
                          {"match": None, "confidence": 0.0, "cited_evidence": [], "reason": "parse_error"})

    def rerank(self, p, cands, ctx=None) -> dict:
        card, schema = rerank_card(p, cands, ctx)
        return self._call(RERANK_SYSTEM, card, schema, {"choice": -1, "confidence": 0.0, "reason": "parse_error"})


def make_llm(model: str):
    if model.startswith("claude-"):
        return ClaudeLLM(model)
    if model.startswith("gemini-") or (model.startswith("gemma-") and os.environ.get("MSM_BACKEND") == "gemini"):
        from .gemini_llm import GeminiLLM
        return GeminiLLM(model)
    from .local_llm import LocalLLM
    return LocalLLM(model)

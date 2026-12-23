"""Open-weight LLM verifier/reranker served locally by llama.cpp (llama-server, OpenAI-compatible API).
Used because no Claude API credits are available. Same prompts (SYSTEM / RERANK_SYSTEM), same evidence
cards and same JSON schemas as the Claude path in msm/llm.py; decoding is greedy (temperature 0) and the
schema is enforced by llama.cpp's JSON-schema grammar. Every call is cached on disk and logged with
model file, tokens and wall-clock latency (CPU only, 4 threads)."""
from __future__ import annotations
import copy, hashlib, json, os, time
import requests
from .llm import SYSTEM, SYSTEM_V2, SCHEMA, RERANK_SYSTEM, rerank_card
PROMPT = os.environ.get("MSM_PROMPT", "v1")   # v1 = original prompt, v2 = stricter prompt (chosen on dev)

URL = os.environ.get("MSM_LOCAL_URL", "http://127.0.0.1:8080")
MODEL = os.environ.get("MSM_LOCAL_MODEL", "qwen2.5-3b-instruct-q4_k_m")
CACHE = os.environ.get("MSM_LOCAL_CACHE", "/tmp/work/cache/local_llm_calls.jsonl")
MAX_TOK = int(os.environ.get("MSM_LOCAL_MAXTOK", "200"))


def _short_reason(schema):
    """Same fields as the Claude schema, but `reason` is generated FIRST (llama.cpp keeps property order),
    so the small model writes its rationale before committing to the verdict; reason capped at 160 chars."""
    s = copy.deepcopy(schema)
    props = {"reason": {"type": "string", "maxLength": 160}}
    props.update({k: v for k, v in s["properties"].items() if k != "reason"})
    s["properties"] = props
    s["required"] = list(props)
    return s


class LocalLLM:
    def __init__(self, model: str = MODEL, url: str = URL, cache: str = CACHE):
        self.model, self.url, self.cache_path = model, url, cache
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        self.cache = {}
        if os.path.exists(cache):
            for line in open(cache):
                r = json.loads(line); self.cache[r["key"]] = r
        self.calls = self.cached_hits = 0
        self.in_tok = self.out_tok = 0
        self.latency = 0.0

    def _key(self, system, card):
        return hashlib.sha256(f"{self.model}|greedy|{system}|{card}".encode()).hexdigest()

    def _call(self, system, card, schema, fallback_out):
        k = self._key(system, card)
        if k in self.cache:
            self.cached_hits += 1; r = self.cache[k]
        else:
            t0 = time.time()
            body = {"model": self.model, "temperature": 0, "seed": 0, "max_tokens": MAX_TOK,
                    "messages": [{"role": "system", "content": system + " Keep reason under 25 words."},
                                 {"role": "user", "content": card}],
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "answer", "schema": _short_reason(schema)}}}
            for attempt in range(60):   # server may be (re)loading the model: wait and retry
                try:
                    resp = requests.post(f"{self.url}/v1/chat/completions", json=body, timeout=900).json()
                    if "choices" in resp:
                        break
                except requests.RequestException:
                    pass
                time.sleep(10)
            else:
                raise RuntimeError("llama-server unavailable")
            t0 = time.time() if attempt else t0
            text = resp["choices"][0]["message"]["content"]
            finish = resp["choices"][0].get("finish_reason")
            try:
                out = json.loads(text); parse_ok = True
            except Exception:
                out = dict(fallback_out); parse_ok = False
            u = resp.get("usage", {})
            r = {"key": k, "model": self.model, "served_by": resp.get("model"), "finish": finish,
                 "parse_ok": parse_ok, "system": system[:40], "card": card, "out": out, "raw": text,
                 "in_tokens": u.get("prompt_tokens", 0), "out_tokens": u.get("completion_tokens", 0),
                 "latency_s": time.time() - t0, "timings": resp.get("timings"), "ts": time.time()}
            with open(self.cache_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            self.cache[k] = r; self.calls += 1; self.latency += r["latency_s"]
        self.in_tok += r["in_tokens"]; self.out_tok += r["out_tokens"]
        return r["out"]

    # same interface as ClaudeVerifier / ClaudeReranker
    def verify(self, card: str) -> dict:
        return self._call(SYSTEM_V2 if PROMPT == "v2" else SYSTEM, card, SCHEMA,
                          {"match": None, "confidence": 0.0, "cited_evidence": [], "reason": "parse_error"})

    def rerank(self, p, cands, ctx=None) -> dict:
        card, schema = rerank_card(p, cands, ctx)
        return self._call(RERANK_SYSTEM, card, schema, {"choice": -1, "confidence": 0.0, "reason": "parse_error"})

"""Gemini verifier/reranker (Google Gemini API, REST generateContent) with the same interface as LocalLLM.
Selected when MSM_LOCAL_MODEL starts with "gemini-" or "gemma-". Key from env GEMINI_API_KEY.
Same prompts, cards and JSON schema as every other verifier; temperature 0; JSON enforced with
responseMimeType + responseSchema. The served model version (modelVersion) is logged for every call,
and every call is cached so runs can be replayed. Free-tier rate limits are handled by waiting and retrying."""
from __future__ import annotations
import hashlib, json, os, time
import requests
from .llm import SYSTEM, SYSTEM_V2, SCHEMA, RERANK_SYSTEM, rerank_card
from .local_llm import PROMPT

CACHE = os.environ.get("MSM_GEMINI_CACHE", "/tmp/work/cache/gemini_calls.jsonl")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
MIN_GAP = float(os.environ.get("MSM_GEMINI_MIN_GAP_S", "7"))   # stay under ~10 requests/minute


def _gschema(s):
    """JSON schema -> Gemini responseSchema (OpenAPI subset: no additionalProperties)."""
    if isinstance(s, dict):
        return {k: _gschema(v) for k, v in s.items() if k not in ("additionalProperties", "maxLength")}
    if isinstance(s, list):
        return [_gschema(v) for v in s]
    return s


class GeminiLLM:
    def __init__(self, model: str, cache: str = CACHE, post=None):
        self.model, self.cache_path = model, cache
        self.post = post or requests.post
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        self.cache = {}
        if os.path.exists(cache):
            for line in open(cache):
                r = json.loads(line); self.cache[r["key"]] = r
        self.calls = self.cached_hits = 0
        self.in_tok = self.out_tok = 0
        self.latency = 0.0; self._last = 0.0

    def _key(self, system, card):
        return hashlib.sha256(f"{self.model}|t0|{system}|{card}".encode()).hexdigest()

    def _call(self, system, card, schema, fallback_out):
        k = self._key(system, card)
        if k in self.cache:
            self.cached_hits += 1; r = self.cache[k]
        else:
            body = {"systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": card}]}],
                    "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                                         "responseSchema": _gschema(schema)}}
            for attempt in range(200):
                wait = MIN_GAP - (time.time() - self._last)
                if wait > 0: time.sleep(wait)
                t0 = time.time(); self._last = t0
                try:
                    resp = self.post(URL.format(m=self.model), json=body, timeout=180,
                                     headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
                except requests.RequestException as e:
                    with open(self.cache_path + ".errors", "a") as f:
                        f.write(json.dumps({"ts": time.time(), "status": "exception", "msg": str(e)[:200]}) + "\n")
                    time.sleep(30); continue
                if resp.status_code == 200:
                    break
                with open(self.cache_path + ".errors", "a") as f:
                    f.write(json.dumps({"ts": time.time(), "status": resp.status_code, "msg": resp.text[:400]}) + "\n")
                if resp.status_code == 429:   # quota: honour the server's retry delay; stop if it is a daily cap
                    import re
                    m = re.search(r'"retryDelay": "(\d+)', resp.text)
                    d = int(m.group(1)) if m else 60
                    if d > 3600:
                        raise RuntimeError(f"Gemini daily free-tier quota exhausted for {self.model} (retry in {d}s)")
                    time.sleep(d + 1); continue
                if resp.status_code in (500, 503):   # model busy: short constant back-off
                    time.sleep(15); continue
                raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:300]}")
            else:
                raise RuntimeError("Gemini API unavailable")
            j = resp.json(); cand = (j.get("candidates") or [{}])[0]
            finish = cand.get("finishReason")
            text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
            try:
                out = json.loads(text); parse_ok = True
            except Exception:
                out = dict(fallback_out); parse_ok = False
            u = j.get("usageMetadata", {})
            r = {"key": k, "model": self.model, "served_by": j.get("modelVersion"), "finish": finish,
                 "parse_ok": parse_ok, "system": system[:40], "card": card, "out": out, "raw": text,
                 "in_tokens": u.get("promptTokenCount", 0),
                 "out_tokens": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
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

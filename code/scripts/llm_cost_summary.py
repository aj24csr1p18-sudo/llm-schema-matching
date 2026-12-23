"""Per-model, per-call-type latency/token summary from the LLM call log (all executed calls)."""
import json, numpy as np
rs = [json.loads(l) for l in open("/tmp/work/cache/local_llm_calls.jsonl")]
out = {}
for m in sorted({r["model"] for r in rs}):
    for kind, pre in [("verify", "You verify"), ("rerank", "You map")]:
        v = [r for r in rs if r["model"] == m and r["system"].startswith(pre)]
        if not v: continue
        out[f"{m}|{kind}"] = {"calls": len(v), "latency_median_s": float(np.median([r["latency_s"] for r in v])),
            "latency_mean_s": float(np.mean([r["latency_s"] for r in v])), "in_tokens_mean": float(np.mean([r["in_tokens"] for r in v])),
            "out_tokens_mean": float(np.mean([r["out_tokens"] for r in v])), "parse_fail": sum(not r["parse_ok"] for r in v),
            "total_latency_h": float(sum(r["latency_s"] for r in v) / 3600)}
json.dump(out, open("results/agent_llm/llm_cost_summary.json", "w"), indent=1)
for k, v in out.items(): print(k, {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})

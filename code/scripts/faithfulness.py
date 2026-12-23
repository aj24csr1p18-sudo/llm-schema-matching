"""Citation-faithfulness check of LLM verdicts, from the call log only (no new LLM calls).
A cited evidence field is UNSUPPORTED if the evidence card did not contain that field
(e.g. 'cluster_context' cited although the card had no cluster context; 'numeric_stats' for text columns)."""
import json, sys, collections
log = sys.argv[1] if len(sys.argv) > 1 else "/tmp/work/cache/local_llm_calls.jsonl"
present = {"names": "column name:", "values": "sample values:", "value_overlap": "value_overlap", "numeric_stats": "numeric stats:",
           "types": " type:", "cluster_context": "cluster_context:"}
out = {}
for model in ["qwen2.5-3b-instruct-q4_k_m", "qwen2.5-7b-instruct-q4_k_m", "qwen2.5-14b-instruct-q4_k_m"]:
  n = n_cite = n_unsup = calls_unsup = 0
  by = collections.Counter(); by_tot = collections.Counter()
  for line in open(log):
    r = json.loads(line)
    if r["model"] != model or not r["system"].startswith("You verify"): continue
    cites = r["out"].get("cited_evidence") or []
    n += 1; bad = 0
    for c in cites:
        n_cite += 1; by_tot[c] += 1
        if present[c] not in r["card"]:
            n_unsup += 1; by[c] += 1; bad = 1
    calls_unsup += bad
  out[model] = {"verify_calls": n, "citations": n_cite, "unsupported_citations": n_unsup,
       "calls_with_unsupported_citation": calls_unsup, "share_calls_unsupported": calls_unsup / max(n, 1),
       "unsupported_by_field": dict(by), "citations_by_field": dict(by_tot)}
res = out
print(json.dumps(res, indent=1))
json.dump(res, open("results/agent_llm/faithfulness_citations.json", "w"), indent=1)

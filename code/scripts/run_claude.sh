#!/bin/bash
# Claude verifier run (same protocol as the open-weight 14B run; every choice made on DEV only).
#   Needs ANTHROPIC_API_KEY in the environment (or `ant auth login`).
#   ./scripts/run_claude.sh select   -> evalset v1 + v2 on the dev hard set (300 calls), picks the prompt by dev accuracy
#   ./scripts/run_claude.sh main     -> on-policy dev rates, then test (ChEMBL, OpenData; k=5,10; seeds 0-4; B=0,25,50,100)
#   ./scripts/run_claude.sh all      -> both
# All calls are cached in cache/claude_calls.jsonl, so an interrupted run resumes at no extra cost.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-/tmp/venv/bin/python}
export MSM_LOCAL_MODEL=${MSM_LOCAL_MODEL:-claude-sonnet-5-6} MSM_CLAUDE_EFFORT=${MSM_CLAUDE_EFFORT:-low}
export MSM_CLAUDE_CACHE=${MSM_CLAUDE_CACHE:-$PWD/cache/claude_calls.jsonl} MSM_GEMINI_CACHE=${MSM_GEMINI_CACHE:-$PWD/cache/gemini_calls.jsonl}
if [[ $MSM_LOCAL_MODEL == gemini-* || $MSM_LOCAL_MODEL == gemma-* ]]; then export MSM_CLAUDE_CACHE=$MSM_GEMINI_CACHE; fi   # cost line reads this log (prices printed are Claude list prices)
mkdir -p logs cache
M=$MSM_LOCAL_MODEL
cost() { $PY - "$MSM_CLAUDE_CACHE" <<'PYEOF'
import json,sys
r=[json.loads(l) for l in open(sys.argv[1])]
i=sum(x["in_tokens"] for x in r); o=sum(x["out_tokens"] for x in r)
print(f"calls {len(r)}  in_tok {i}  out_tok {o}  cost_usd(Opus $4/$20) {i*4e-6+o*20e-6:.2f} (Sonnet $2/$10) {i*2e-6+o*10e-6:.2f}  refusals {sum(x['finish']=='refusal' for x in r)}")
PYEOF
}
if [[ $1 == select || $1 == all ]]; then
  for P in ${PROMPTS:-v2}; do   # strict prompt only by default (budget); PROMPTS="v1 v2" for both
    MSM_PROMPT=$P $PY scripts/run_agent_llm.py --stage evalset > logs/evalset_${M}_$P.log 2>&1
    tail -1 logs/evalset_${M}_$P.log
  done
  $PY - "$M" > results/agent_llm/prompt_choice_$M.txt <<'PYEOF'
import json,sys
import os
m=sys.argv[1]; a={p: json.load(open(f"results/agent_llm/evalset_{m}_{p}.json"))["acc"] for p in ["v1","v2"] if os.path.exists(f"results/agent_llm/evalset_{m}_{p}.json")}
print(max(a, key=a.get))
PYEOF
  echo "prompt chosen on dev: $(cat results/agent_llm/prompt_choice_$M.txt)"; cost
fi
if [[ $1 == main || $1 == all ]]; then
  export MSM_PROMPT=$(cat results/agent_llm/prompt_choice_$M.txt)
  $PY scripts/run_agent_llm.py --stage devpolicy --policies network --dev_budget 50 --dev_seeds 0 1 2 > logs/devpolicy_${M}_$MSM_PROMPT.log 2>&1
  cost
  $PY scripts/run_agent_llm.py --stage test --domains ChEMBL OpenData --ks 5 10 --seeds 0 1 2 3 4 \
     --budgets 0 25 50 100 --configs soft/network hard/network > logs/test_${M}_$MSM_PROMPT.log 2>&1
  $PY scripts/llm_test_stats.py ${M}_$MSM_PROMPT > logs/test_stats_${M}_$MSM_PROMPT.log 2>&1 || true
  cost
fi

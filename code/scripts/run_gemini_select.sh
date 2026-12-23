#!/bin/bash
# Dev-only selection among the free-tier Gemini API models: both prompts on the dev hard set (150 pairs each).
# Models run in parallel (free-tier quotas are per model); each model has its own call log.
cd "$(dirname "$0")/.."
export MSM_BACKEND=gemini   # gemma-* names go to the Gemini API, not llama.cpp
one() { m=$1
  for P in v2 v1; do
    MSM_GEMINI_CACHE=$PWD/cache/gemini_calls_$m.jsonl MSM_LOCAL_MODEL=$m MSM_PROMPT=$P \
      /tmp/venv/bin/python scripts/run_agent_llm.py --stage evalset > logs/evalset_${m}_$P.log 2>&1
    echo "$m $P $(tail -1 logs/evalset_${m}_$P.log)"
  done; }
for m in ${MODELS:-gemini-3.8-flash gemma-4-31b-it}; do one $m & done; wait   # gemini-4-hydrogen: free tier is 20 requests/day, too few

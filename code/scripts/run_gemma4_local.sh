#!/bin/bash
# Gemma 4 26B-A4B (open weights, llama.cpp) as verifier. Idempotent: every call is cached, so rerunning resumes.
# Rule fixed in advance: prompt chosen by dev hard-set accuracy; the test stage runs only if that accuracy
# beats the current verifier (Qwen2.5-14B, strict prompt: 0.893 on the same dev set).
cd "$(dirname "$0")/.."
export MSM_LOCAL_MODEL=gemma-4-26b-a4b-it-ud-iq4_xs
M=$MSM_LOCAL_MODEL
./run_llm_server.sh gemma4-26b || exit 1
for P in v2 v1; do
  MSM_PROMPT=$P /tmp/venv/bin/python scripts/run_agent_llm.py --stage evalset > logs/evalset_${M}_$P.log 2>&1
  echo "$P $(tail -1 logs/evalset_${M}_$P.log)"
done
read P ACC < <(/tmp/venv/bin/python -c "
import json; a={p: json.load(open(f'results/agent_llm/evalset_$M'+'_'+p+'.json'))['acc'] for p in ['v1','v2']}
b=max(a,key=a.get); print(b, a[b])")
echo "$P" > results/agent_llm/prompt_choice_$M.txt; echo "dev choice $P acc $ACC"
/tmp/venv/bin/python -c "import sys; sys.exit(0 if $ACC > 0.8934 else 1)" || { echo "not better than 14B on dev; stop"; exit 0; }
export MSM_PROMPT=$P
T=results/agent_llm/test_${M}_${P}_trace.jsonl; [ -f $T ] && mv $T logs/trace_${M}_partial_$(date +%s).jsonl   # restart-safe
/tmp/venv/bin/python scripts/run_agent_llm.py --stage devpolicy --policies network --dev_budget 50 --dev_seeds 0 1 2 > logs/devpolicy_${M}_$P.log 2>&1 || exit 1
/tmp/venv/bin/python scripts/run_agent_llm.py --stage test --domains ChEMBL OpenData --ks 5 10 --seeds 0 1 2 3 4 \
   --budgets 0 25 50 100 --configs soft/network hard/network > logs/test_${M}_$P.log 2>&1 || exit 1
/tmp/venv/bin/python scripts/llm_test_stats.py ${M}_$P > logs/test_stats_${M}_$P.log 2>&1
echo done

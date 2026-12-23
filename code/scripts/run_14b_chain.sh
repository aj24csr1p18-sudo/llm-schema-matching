#!/bin/bash
# 14B / strict prompt (chosen on the dev hard set): on-policy dev error rates, then test domains.
cd /tmp/work/repo
while pgrep -f "stage evalset" >/dev/null; do sleep 15; done
export MSM_LOCAL_MODEL=qwen2.5-14b-instruct-q4_k_m MSM_PROMPT=v2
/tmp/venv/bin/python scripts/run_agent_llm.py --stage devpolicy --policies network --dev_budget 50 --dev_seeds 0 1 2 > logs/devpolicy_14b_v2.log 2>&1 || exit 1
/tmp/venv/bin/python scripts/run_agent_llm.py --stage test --domains ChEMBL OpenData --ks 5 10 --seeds 0 1 2 3 4 \
   --budgets 0 25 50 --configs soft/network hard/network > logs/test_14b_v2.log 2>&1

#!/bin/bash
# 7B real-LLM Valentine-MS test runs (resumable; LLM calls cached). Waits for the 7B devpolicy run.
cd /tmp/work/repo
export MSM_LOCAL_MODEL=qwen2.5-7b-instruct-q4_k_m
while pgrep -f "stage devpolicy" > /dev/null; do sleep 20; done
./run_llm_server.sh 7b || exit 1
for D in ChEMBL OpenData; do
  /tmp/venv/bin/python scripts/run_agent_llm.py --stage test --domains $D --budgets 0 25 50 --configs soft/network soft/network/offpolicy-eps hard/network --tag _$D > logs/agent_llm_test7b_$D.log 2>&1
done
echo done > logs/chain3.done

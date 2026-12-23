#!/bin/bash
# Real-LLM Valentine-MS test runs (resumable; all LLM calls cached). Waits for devpolicy to finish.
cd /tmp/work/repo
while pgrep -f "stage devpolicy" > /dev/null; do sleep 20; done
./run_llm_server.sh 3b || exit 1
P=/tmp/venv/bin/python
for D in ChEMBL OpenData; do
  $P scripts/run_agent_llm.py --stage test --domains $D --budgets 0 25 50 --configs soft/network soft/network/offpolicy-eps hard/network soft/margin soft/random --tag _${D}_a > logs/agent_llm_test_${D}_a.log 2>&1
done
for D in ChEMBL OpenData; do
  $P scripts/run_agent_llm.py --stage test --domains $D --budgets 100 --configs soft/network hard/network soft/network/offpolicy-eps --tag _${D}_b > logs/agent_llm_test_${D}_b.log 2>&1
done
echo CHAIN2_DONE > logs/chain2.done

#!/bin/bash
cd /tmp/work/repo
run() {
  pkill -x llama-server; sleep 3
  ./run_llm_server.sh $1 || { echo "server $1 failed"; return 1; }
  for P in $3; do
    [ -f results/agent_llm/evalset_$2_$P.json ] && continue
    MSM_LOCAL_MODEL=$2 MSM_PROMPT=$P /tmp/venv/bin/python scripts/run_agent_llm.py --stage evalset > logs/evalset_$2_$P.log 2>&1
  done
}
while [ ! -f results/agent_llm/evalset_qwen3.5-9b-q8_0_v2.json ]; do sleep 15; done
pkill -f run_newmodels_eval.sh; pkill -f "stage evalset"; sleep 2
run q36-35b qwen3.6-35b-a3b-ud-iq3_s "v2 v1"
run q35-9b qwen3.5-9b-q8_0 "v1"
echo ALLDONE

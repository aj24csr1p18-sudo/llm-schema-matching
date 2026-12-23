#!/bin/bash
cd /tmp/work/repo
F=results/agent_llm/evalset_qwen3.6-35b-a3b-ud-iq3_s_v1.json
while [ ! -f $F ]; do sleep 15; done
pkill -f run_newmodels_eval2.sh; pkill -f "stage evalset"; sleep 2
ACC=$(python3 -c "import json;print(json.load(open('$F'))['acc'])")
BEST=$(python3 -c "import json;print(json.load(open('results/agent_llm/evalset_qwen2.5-14b-instruct-q4_k_m_v2.json'))['acc'])")
if python3 -c "import sys; sys.exit(0 if $ACC > $BEST else 1)"; then echo "35B v1 better ($ACC > $BEST): stop for review"; exit 0; fi
echo "14B strict stays best ($BEST >= $ACC); running B=100"
pkill -x llama-server; sleep 3
exec scripts/resume_14b_test.sh

#!/bin/bash
cd /tmp/work/repo
export MSM_LOCAL_MODEL=qwen2.5-14b-instruct-q4_k_m MSM_PROMPT=v2
./run_llm_server.sh 14b || exit 1
/tmp/venv/bin/python scripts/run_agent_llm.py --stage test --domains ChEMBL OpenData --ks 5 10 --seeds 0 1 2 3 4 \
   --budgets 0 25 50 100 --configs soft/network hard/network >> logs/test_14b_v2.log 2>&1

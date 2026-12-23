#!/bin/bash
# Real-LLM experiment chain (resumable: all LLM calls are cached on disk).
cd /tmp/work/repo
./run_llm_server.sh 3b || exit 1
/tmp/venv/bin/python scripts/run_gdc_agent.py --oracle local --seeds 0 1 2 3 4 > logs/gdc_agent_local_3b.log 2>&1
/tmp/venv/bin/python scripts/run_agent_llm.py --stage test --domains ChEMBL --budgets 0 25 50 100 --configs soft/network hard/network soft/margin soft/random --tag _ChEMBL > logs/agent_llm_test_ChEMBL.log 2>&1
/tmp/venv/bin/python scripts/run_agent_llm.py --stage test --domains OpenData --budgets 0 25 50 100 --configs soft/network hard/network soft/margin soft/random --tag _OpenData > logs/agent_llm_test_OpenData.log 2>&1
echo CHAIN_DONE >> logs/agent_llm_test_OpenData.log

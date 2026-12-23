#!/bin/bash
# Dev-only selection of newer verifiers on the fixed dev hard set. Resumable: answers are cached.
cd /tmp/work/repo
run() { # $1 server key, $2 alias
  pkill -x llama-server; sleep 3
  ./run_llm_server.sh $1 || { echo "server $1 failed"; return 1; }
  for P in v2 v1; do
    [ -f results/agent_llm/evalset_$2_$P.json ] && continue
    MSM_LOCAL_MODEL=$2 MSM_PROMPT=$P /tmp/venv/bin/python scripts/run_agent_llm.py --stage evalset > logs/evalset_$2_$P.log 2>&1
  done
}
until grep -q done9 logs/dl_new.log 2>/dev/null; do sleep 20; done
run q35-9b qwen3.5-9b-q8_0
until grep -q done35 logs/dl_new.log 2>/dev/null; do sleep 20; done
run q36-35b qwen3.6-35b-a3b-ud-iq3_s
echo ALLDONE

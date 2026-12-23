#!/bin/bash
# Restart-safe: archive the partial trace (the CSV is rewritten in full on each run) and replay from the call cache.
cd /tmp/work/repo
T=results/agent_llm/test_qwen2.5-14b-instruct-q4_k_m_v2_trace.jsonl
[ -f $T ] && mv $T logs/trace_14b_partial_$(date +%s).jsonl
exec scripts/run_14b_test.sh

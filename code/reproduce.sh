#!/usr/bin/env bash
# Re-runs every experiment reported in the manuscript, in the order they were run. CPU only.
set -euo pipefail
PY=${PY:-python}
M="ours_evid name serial overlap valentine_coma valentine_simflood valentine_jaccard"
# (valentine_distribution, valentine_coma_inst and valentine_cupid were computed for TPC-DI only; the
#  distribution matcher crashed with a PuLP/CBC error on OpenData/ChEMBL, so they are NOT reported.)
for d in TPC-DI OpenData ChEMBL; do $PY scripts/compute_scores.py $d $M; done
$PY scripts/run_network.py --methods ours_evid name serial --pool all
$PY scripts/run_network.py --methods valentine_coma valentine_simflood valentine_jaccard
$PY scripts/run_network.py --methods ours_evid serial --pool noisy
$PY scripts/run_gdc.py --methods ours_evid serial name
$PY scripts/run_gdc_magneto.py
# simulated oracles
for d in OpenData ChEMBL TPC-DI; do $PY scripts/run_agent_sim.py --domains $d --budgets 0 20 50 100 200; done
for d in TPC-DI ChEMBL; do $PY scripts/run_agent_sim2.py --domains $d; done
$PY scripts/run_agent_sim2.py --domains OpenData --ks 5
$PY scripts/run_agent_sim2.py --domains OpenData --ks 10 --only hard/network soft/network soft/network/sticky soft/network/no-selfcorrect soft/margin soft/random soft/topscore --tag _k10
$PY scripts/run_agent_sim2.py --domains TPC-DI ChEMBL OpenData --only soft/network/no-propagation --tag _noprop
$PY scripts/run_gdc_agent.py --oracle sim
# real open-weight LLM (llama.cpp server on :8080, see run_llm_server.sh; models pinned in logs/llm_versions.txt)
./run_llm_server.sh 3b
$PY scripts/run_agent_llm.py --stage dev --ndev 200
$PY scripts/run_agent_llm.py --stage devpolicy --dev_budget 50 --dev_seeds 0 1 2
$PY scripts/run_gdc_agent.py --oracle local --seeds 0 1 2 3 4
$PY scripts/gdc_llm_tests.py results/gdc/gdc_agent_qwen2.5-3b-instruct-q4_k_m_per_item.csv
pkill -f llama-server || true; ./run_llm_server.sh 7b
export MSM_LOCAL_MODEL=qwen2.5-7b-instruct-q4_k_m
$PY scripts/run_agent_llm.py --stage dev --ndev 200
$PY scripts/run_agent_llm.py --stage devpolicy --policies network --dev_budget 50 --dev_seeds 0 1 2
for D in ChEMBL OpenData; do
  $PY scripts/run_agent_llm.py --stage test --domains $D --budgets 0 25 50 --configs soft/network soft/network/offpolicy-eps hard/network --tag _$D
done
# verifier/prompt selection on a fixed DEV hard set (pairs selected by the network policy, 7B run above)
$PY scripts/run_agent_llm.py --stage hardset
for P in v1 v2; do MSM_PROMPT=$P $PY scripts/run_agent_llm.py --stage evalset; done
pkill -f llama-server || true; ./run_llm_server.sh 14b
export MSM_LOCAL_MODEL=qwen2.5-14b-instruct-q4_k_m
for P in v2 v1; do MSM_PROMPT=$P $PY scripts/run_agent_llm.py --stage evalset; done
# chosen on DEV: 14B + strict prompt (v2)
export MSM_PROMPT=v2
$PY scripts/run_agent_llm.py --stage devpolicy --policies network --dev_budget 50 --dev_seeds 0 1 2
$PY scripts/run_agent_llm.py --stage test --domains ChEMBL OpenData --ks 5 10 --seeds 0 1 2 3 4 --budgets 0 25 50 --configs soft/network hard/network
$PY scripts/llm_test_stats.py qwen2.5-14b-instruct-q4_k_m_v2
$PY scripts/shift_diagnostic.py qwen2.5-14b-instruct-q4_k_m_v2
unset MSM_PROMPT
# calibration and abstention (no LLM)
$PY scripts/calib_abstain.py
$PY scripts/faithfulness.py; $PY scripts/llm_cost_summary.py
$PY scripts/make_tables.py paper_tables

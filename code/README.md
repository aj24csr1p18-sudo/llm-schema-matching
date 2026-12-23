# Multi-source schema matching on a no-merge column graph (SAGE extension, TKDE draft)

All numbers in the paper must come from files under `results/` produced by these scripts.

## Setup
python3 -m venv venv && venv/bin/pip install valentine pandas numpy scipy scikit-learn networkx anthropic torch sentence-transformers
# NLTK data for Cupid: NLTK_ALLOW_PROXIED_URLOPEN=1 python -c "import nltk;[nltk.download(x) for x in ['punkt_tab','omw-1.4','stopwords','wordnet']]"
# Data: Valentine (Zenodo 10.5281/zenodo.5084605, CC BY 4.0) -> $VALENTINE_ROOT
#       GDC (github.com/VIDA-NYU/data-harmonization-benchmark, datasets/GDC_new.tar.gz) -> $GDC_ROOT
# Magneto baseline: git clone github.com/VIDA-NYU/magneto-matcher -> $MAGNETO_DIR=<clone>/algorithms/magneto

## Reproduce (CPU only; roughly 12-15 h on 4 cores, most of it 7B LLM calls)
bash reproduce.sh

## Layout
msm/data.py      loaders (Valentine pairs, Valentine-MS networks, GDC)
msm/profile.py   column profiles + cached sentence embeddings (all-mpnet-base-v2)
msm/scorers.py   evidence channels, our combined scorer, Valentine baselines as score matrices
msm/network.py   no-merge graph, pairwise vs network (constrained consistency clustering) decisions, metrics
msm/agent.py     budgeted consistency-guided verification loop (policies + ablations)
msm/llm.py       prompts/evidence cards/schemas, Claude verifier (not used: no API credits), simulated oracles
msm/local_llm.py open-weight verifier/reranker via llama.cpp (greedy, JSON-schema grammar, on-disk call cache)
msm/calibrate.py logistic calibration of scores (dev only)
scripts/         experiment drivers; results/ raw CSV/JSON outputs; logs/ run logs

## Protocol
Dev domain = Valentine TPC-DI (all thresholds/weights chosen there). Test = OpenData, ChEMBL.
GDC: (tau, beta) chosen by leave-one-study-out. Seeds 0-4 select network compositions.

## LLM
llama.cpp (commit in logs/llm_versions.txt) serving Qwen2.5-3B/7B-Instruct GGUF Q4_K_M (HF revisions and SHA-256
in logs/). Every call (prompt card, raw answer, parsed answer, tokens, latency) is in cache/local_llm_calls.jsonl;
re-running any script replays from this cache without new calls.
## Known gaps
- Valentine distribution/COMA-inst/Cupid matchers not reported (crash / incomplete on test domains).
- Claude verifier code path exists but was never executed.

## Stronger verifier (added 2026-12-22)
- Models: Qwen2.5-3B/7B/14B-Instruct, Q4_K_M GGUF, llama.cpp on CPU (`./run_llm_server.sh 3b|7b|14b`; the server runs with `--cache-ram 0 -c 4096` so the 14B model fits in 15 GB).
- Prompts: `MSM_PROMPT=v1` (original) or `v2` (strict, `msm/llm.py: SYSTEM_V2`). Result files carry the prompt in their name when it is not v1.
- Selection on DEV only: `results/agent_llm/dev_hardset.json` (150 policy-selected TPC-DI pairs) and `evalset_<model>_<prompt>.json`.
- Test: `results/agent_llm/test_qwen2.5-14b-instruct-q4_k_m_v2.csv` (+ `_trace.jsonl`), paired tests in `test_stats_*.json`, label-free shift check in `shift_diagnostic_*.csv`.
- Calibration and abstention: `scripts/calib_abstain.py` -> `results/calibration/`.
- Every LLM call is in `cache/local_llm_calls.jsonl`; rerunning any stage replays from it without new calls.

## Claude verifier (prepared, not yet run)
`msm/claude_llm.py` provides the same interface as the open-weight verifier. With `ANTHROPIC_API_KEY` set:
`./scripts/run_claude.sh select` (dev hard set, both prompts, prints measured token cost), then
`./scripts/run_claude.sh main` (on-policy dev rates, then test domains with the dev-chosen prompt).
Model `claude-opus-5-6`, effort `medium`, structured JSON output, no cross-model fallback (refusal = no answer).

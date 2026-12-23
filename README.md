# Consistency-Guided Verification with Noisy LLM Oracles for Multi-Source Schema Matching

Code, data artefacts and manuscript source for the article by Jaya Prakash Arjarapu and Radha Krishna Pisipati
(National Institute of Technology Warangal). Corresponding author: Jaya Prakash Arjarapu.

## Contents
- `code/` – implementation (`msm/`), experiment scripts (`scripts/`), configurations, seeds, logs and every raw result
  file behind the tables (`results/`), and the complete LLM call logs (`cache/`: prompt card, answer, tokens, latency,
  serving model). See `code/README.md` for installation and `code/reproduce.sh` for the full pipeline.
- `code/scripts/export_light.py` – builds the compact network/profile file (`code/light/networks.pkl`) that lets the
  LLM-verifier runs be repeated without the raw Valentine data.
- `slides/` – Beamer slides (`slides.tex`) explaining the pipeline stage by stage on a small toy example; all numbers come from `code/scripts/toy_example.py`.
- `manuscript/` – LaTeX source of the article (`main.tex`) and the supplementary material (`supp.tex`), with PDFs.

## Data
Valentine (Zenodo, DOI 10.5281/zenodo.5084605, CC BY 4.0) and the GDC benchmark
(github.com/VIDA-NYU/data-harmonization-benchmark) are not redistributed here; `code/README.md` explains where to put them.

## LLM runs
Open-weight models were served locally with llama.cpp (model files, revisions and SHA-256 checksums in
`code/logs/llm_versions.txt` and `code/logs/model_sha256.txt`). The Claude Sonnet 5.6 run used the Anthropic API
(`code/msm/claude_llm.py`, `code/scripts/run_claude.sh`); its call log is `code/cache/claude_calls_sonnet56.jsonl`.
All reported LLM results replay from these logs without further API calls.

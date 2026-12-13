# Aging in long-lived LLM agents: artifact

Code, inputs and raw results for a study of how the state of long-running LLM agents grows and degrades over time, and what mitigations cost.

## Scope
- **Agent arm (complete).** Two agent stacks, A1 (LangGraph with a SQLite checkpointer) and A2 (mem0), under six maintenance conditions (none, compaction, context reset, pruning, time restart, threshold restart). Hosted `qwen/qwen3-32b` through OpenRouter, 1,000 interactions per run, 60 planted facts with 20 later corrected, probes every 250 interactions.
- **Repeats (v2).** 16 further hosted runs on four new workload seeds (A1 none, context reset and pruning, seeds 1 to 4; A2 none and compaction, seeds 1 and 2).
- **Storage replay (v2).** 37 cells that replay one recorded A1 conversation into checkpoint stores (full snapshots, context reset, trimming, keep-last-N, delta channels) without model calls.
- **Not done.** The runtime soaks (five 72-hour runs on Ollama and mlx-lm) were not run; `scripts/soak_*.sh` are kept as written and are untested.

## Layout
- `FINDINGS.md`, `THREATS.md`, `REPRO.md`, `PLAN.md`, `SUBSTITUTIONS.md`, `NOTES-analysis.md`: results, threats to validity, how to reproduce, and deviations. `RETURN-README.md` and `NOTES-v2.md` describe the two result bundles.
- `src/`, `cases/`, `cases_seeds/`, `scripts/`, `tools/`: harness, workloads, seed manifests, and the replay and repeat tools.
- `results/p6a/raw/`: per-run records. The A1 SQLite checkpoint databases are not included (about 1.9 GB each); their size tables are in `results/p6a/tables/`.
- `results/p6a/replay/`: the 37 replay cells. `results/p6a/repeats.jsonl`: the repeat batch log.
- `results/p6a/cost.jsonl` (first bundle) and `cost-v2.jsonl` (v2 additions): per-call cost ledgers. Total hosted spend was about 8.25 USD for the first bundle and about 8.4 USD for the v2 repeats.
- `pyproject.toml`, `uv.lock`, `Makefile`: environment (`uv sync --frozen`).

## Caveats
- The first bundle has one run per cell. The repeats cover only part of the grid.
- Hosted latency is confounded by provider load and is not used as an aging measure.
- Replay timings were taken on a laptop on battery and are indicative only. One replay cell (`full`, n = 2000) was not run for lack of disk.
- One `gen_id` in `cost.jsonl` was replaced by a hash prefix (see `RETURN-README.md`).

Licensed under the MIT License (`LICENSE`), which covers the code and the data files in this repository.

No API keys are included.
